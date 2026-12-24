"""Task state, repository tools and localization reward."""
from __future__ import annotations

import ast
import difflib
import functools
import json
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .common import ROOT, read_jsonl, rg_binary
from .repository_workspace import WorkspaceManager


def f1(predicted: set[str], gold: set[str]) -> float:
    return 2 * len(predicted & gold) / (len(predicted) + len(gold)) if predicted or gold else 0.0


@lru_cache(maxsize=2048)
def function_spans(source: str) -> dict[str, tuple[int, int]]:
    """Derive names from visible repository source, never from task labels."""
    spans = {}
    def walk(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                # The innermost enclosing symbol owns each search hit.
                spans[name] = (child.lineno, child.end_lineno)
                walk(child, name + ".")
            elif not isinstance(child, ast.expr):
                # Python expressions cannot contain a def or class statement.
                walk(child, prefix)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # Synthetic defects can break syntax. Literal search and line reading
        # must still work; never infer symbols from hidden localization labels.
        return {}
    walk(tree)
    return spans


class TaskStore:
    def __init__(self, paths: list[Path]):
        self.tasks = {}
        self.workspace_manager = WorkspaceManager(ROOT)
        for path in paths:
            for row in read_jsonl(path):
                if row["task_id"] in self.tasks:
                    raise ValueError("Duplicate task_id")
                self.tasks[row["task_id"]] = row


def multilevel_scores(locations: list[dict], file_changes: list[dict]) -> dict:
    files, modules, entities = set(), set(), set()
    for location in locations:
        file = location.get("file")
        if not file or not file.strip():
            files, modules, entities = set(), set(), set()
            break
        cls, fn = location.get("class_name"), location.get("function_name")
        files.add(file)
        if cls or fn:
            modules.add(f"{file}:{cls or fn}")
        if fn:
            entities.add(f"{file}:{cls + '.' if cls else ''}{fn}")
    gold_files = {c['file'] for c in file_changes if c.get('file')}
    gold_modules = {s for c in file_changes for s in ((c.get('changes') or {}).get('edited_modules') or [])}
    gold_entities = {s for c in file_changes for s in ((c.get('changes') or {}).get('edited_entities') or [])}
    return {"file_f1": f1(files, gold_files), "module_f1": f1(modules, gold_modules),
            "function_f1": f1(entities, gold_entities)}


def audited_tool(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        event = {"action": method.__name__, "args": list(args), "params": kwargs}
        self._tool_events.append(event)
        try:
            result = method(self, *args, **kwargs)
            event.update(ok=True, response=str(result))
            return result
        except Exception as exc:
            event.update(ok=False, error=str(exc))
            raise
    return wrapped


class LocalizationEnv:
    """Repository access and inspection budget for one localization attempt."""

    def __init__(self, store: TaskStore, max_calls: int = 6, max_chars: int = 2000,
                 trace_path: Path | None = None, trace_context: dict | None = None):
        self._store, self._max_calls = store, max_calls
        self._max_chars, self._trace_path = max_chars, trace_path
        self._trace_context = trace_context
        self._task = None

    def reset(self, task_id: str, **kwargs) -> str:
        self._task = self._store.tasks[task_id]
        if self._task.get("lazy_workspace"):
            self._workspace_lease = self._store.workspace_manager.acquire(self._task)
            self._root = self._workspace_lease.path
        else:
            self._workspace_lease = None
            self._root = (ROOT / self._task["workspace"]).resolve()
        self._calls, self._closed, self._trace = 0, False, []
        self._locations = []
        self._tool_events = []
        self._cached_reward = None
        return ""

    def _path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or any(p in {"..", ".git"} for p in path.parts):
            raise ValueError("Only repository-relative paths are allowed")
        resolved = (self._root / path).resolve()
        if not resolved.is_relative_to(self._root) or (self._root / path).is_symlink():
            raise ValueError("Path is outside the repository or is a symlink")
        return resolved

    def _action(self, action: str, params: dict):
        # Repeated reads still cost budget, but are not exceptional. Recovering from
        # truncation or a changed page can legitimately revisit the same source.
        if self._task is None:
            raise ValueError("Environment has not been reset")
        if self._closed:
            raise ValueError("Diagnosis already submitted. End your response.")
        self._calls += 1
        self._trace.append({"action": action, "params": params})
        if self._calls > self._max_calls:
            raise ValueError(self._feedback("Inspection budget exhausted. Submit from the functions already read."))

    def _feedback(self, text: str) -> str:
        remaining = max(0, self._max_calls - self._calls)
        return text + f"\n[Inspection calls left: {remaining}. Submit location objects with file, class_name and function_name when ready.]"

    def read_lines(self, path: str, start: int = 1, end: int = 60) -> str:
        """Read a bounded range of numbered lines from a source file.

        Args:
            path: Repository-relative source path.
            start: First line, numbered from one.
            end: Last line; at most 100 lines may be read per call.
        """
        self._action("read_lines", {"path": path, "start": start, "end": end})
        file = self._path(path)
        if not file.is_file() or file.stat().st_size > 1024 * 1024:
            raise ValueError("Not a small source file")
        if start < 1 or end < start or end - start >= 100:
            valid_start = max(1, start)
            raise ValueError(self._feedback(
                f"Invalid range start={start}, end={end}. Use start={valid_start}, end={valid_start + 39}; "
                "end must be >= start and at most start+99."
            ))
        lines = file.read_text(errors="replace").splitlines()
        shown = "\n".join(f"{i}: {line}" for i, line in enumerate(lines[start - 1:end], start))[:self._max_chars]
        if not shown:
            return self._feedback(f"No lines in that range. File has {len(lines)} lines; use list_symbols for function locations.")
        visible_lines = {int(line.split(":", 1)[0]) for line in shown.splitlines() if line.split(":", 1)[0].isdigit()}
        spans = function_spans(file.read_text())
        names = set()
        for number in visible_lines:
            containing = [(b-a, name) for name, (a,b) in spans.items() if a <= number <= b]
            if containing:
                names.add(min(containing)[1])
        shown += "\nFunctions in displayed source: " + (", ".join(sorted(names)) or "none; use list_symbols and read a function's line range")
        return self._feedback(shown)

    @audited_tool
    def list_files(self, directory: str = ".", offset: int = 0) -> str:
        """List Python files with pagination; a next offset means more files exist.

        Args:
            directory: Repository-relative directory, usually dot.
            offset: Zero-based file offset; initially zero.
        """
        self._action("list_files", {"directory": directory, "offset": offset})
        base = self._path(directory)
        if not base.is_dir() or offset < 0:
            raise ValueError(self._feedback("Use an existing directory and nonnegative offset."))
        rows = sorted(str(p.relative_to(self._root)) for p in base.rglob("*.py")
                      if not p.is_symlink() and p.resolve().is_relative_to(self._root))
        return self._page(rows, offset)

    def _page(self, rows: list[str], offset: int) -> str:
        page, size = [], 0
        for row in rows[offset:]:
            if page and size + len(row) + 1 > self._max_chars:
                break
            page.append(row)
            size += len(row) + 1
        nxt = offset + len(page)
        end = f"Next offset: {nxt}" if nxt < len(rows) else "End of results."
        return self._feedback("\n".join(page) + f"\n{end} Total matches: {len(rows)}.")

    @audited_tool
    def list_symbols(self, path: str, query: str = "", offset: int = 0) -> str:
        """List real functions and line ranges, optionally filtering names, with pagination.

        Args:
            path: Exact repository-relative Python file path.
            query: Case-insensitive substring of the function or class name; empty lists all.
            offset: Zero-based offset within matching functions, initially zero.
        """
        self._action("list_symbols", {"path": path, "query": query, "offset": offset})
        file = self._path(path)
        if not file.is_file() or file.suffix != ".py" or offset < 0:
            raise ValueError(self._feedback("Use an existing .py file and nonnegative offset."))
        rows = [f"{path}:{name} lines {a}-{b}" for name, (a,b) in function_spans(file.read_text()).items()
                if query.lower() in name.lower()]
        return self._page(rows, offset)

    @audited_tool
    def read_function(self, path: str, symbol: str, offset: int = 0) -> str:
        """Read source by exact function name without guessing line numbers.

        Args:
            path: Repository-relative .py path returned by search or list_files.
            symbol: Exact function or Class.method name returned by search or list_symbols.
            offset: Line offset within the function, zero initially; use the returned next offset.
        """
        self._action("read_function", {"path": path, "symbol": symbol, "offset": offset})
        file = self._path(path)
        if not file.is_file() or file.suffix != ".py":
            raise ValueError(self._feedback("Use an existing .py file returned by search."))
        source = file.read_text()
        spans = function_spans(source)
        if symbol not in spans:
            # A unique short method name can be resolved from source alone.
            candidates = [name for name in spans if name.endswith('.' + symbol)]
            if len(candidates) == 1:
                symbol = candidates[0]
        if symbol not in spans:
            close = difflib.get_close_matches(symbol, spans, n=4, cutoff=.3)
            raise ValueError(self._feedback(f"Unknown function. Similar source names: {close}. Use list_symbols with query."))
        start, end = spans[symbol]
        if offset < 0 or start+offset > end:
            raise ValueError(self._feedback(f"Offset must be between 0 and {end-start}."))
        lines = source.splitlines()
        rendered, size = [], 0
        for i in range(start+offset, end+1):
            text = f"{i}: {lines[i-1]}"
            if rendered and (size+len(text)>self._max_chars or len(rendered)>=60): break
            rendered.append(text[:self._max_chars])
            size += len(text)+1
        relative = str(file.relative_to(self._root))
        nxt = offset+len(rendered)
        more = f"Next offset: {nxt}" if start+nxt <= end else "End of function."
        return self._feedback(f"{relative}:{symbol}\n" + "\n".join(rendered) + "\n" + more)

    @audited_tool
    def search(self, text: str, directory: str = '.') -> str:
        """Find source functions containing literal text; return exact path, symbol and location.

        Args:
            text: A distinctive identifier or symptom keyword from the issue or CI log.
            directory: Repository-relative directory or file; dot searches the repository.
        """
        self._action('search', {'text': text, 'directory': directory})
        base = self._path(directory)
        if not base.exists() or not 1 <= len(text) <= 200:
            raise ValueError(self._feedback('Use an existing path (or dot) and 1-200 characters.'))
        relative = str(base.relative_to(self._root))
        if self._workspace_lease is None or not isinstance(text, str):
            body = self._search_body(text, relative)
        else:
            body = self._workspace_lease.cached_search(
                (text, relative, self._max_chars), lambda: self._search_body(text, relative)
            )
        # The remaining inspection budget belongs to this trajectory.
        return self._feedback(body)

    def _search_body(self, text: str, relative: str) -> str:
        # All matches contribute before ranking. Default rg parallel traversal
        # and per-file --max-count would make late functions invisible.
        result = subprocess.run([rg_binary(), '--sort', 'path', '--fixed-strings', '--line-number',
            '--with-filename', '--no-heading', '--color', 'never', '--glob', '*.py', '--',
            text, relative], cwd=self._root, text=True,
            capture_output=True, timeout=3)
        if result.returncode not in (0, 1):
            raise ValueError(self._feedback('Search failed; use list_files to find valid paths.'))
        spans_by_path, grouped = {}, defaultdict(list)
        for line in result.stdout.splitlines():
            path, number, content = line.split(':', 2)
            path = path.removeprefix('./')
            if path not in spans_by_path:
                spans_by_path[path] = function_spans(self._path(path).read_text())
            spans = spans_by_path[path]
            line_number = int(number)
            owners = [(end-start, name) for name,(start,end) in spans.items() if start <= line_number <= end]
            owner = min(owners)[1] if owners else None
            grouped[(path, owner)].append((line_number, content.strip()))
        if not grouped:
            return 'No matches. Try another keyword or directory.'

        lengths = [end-start+1 for path,name in grouped if name
                   for start,end in [spans_by_path[path][name]]]
        average_length = sum(lengths) / max(1, len(lengths))

        def rank(item):
            (path, name), matches = item
            auxiliary = any(part in {'test','tests','docs','examples'} for part in path.split('/'))
            if name:
                start, end = spans_by_path[path][name]
                tf = sum(max(1, content.count(text)) for _,content in matches)
                # BM25-style term saturation and function-length normalization.
                score = tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * (end-start+1) / average_length))
            else:
                score = 0.0
            return auxiliary, name is None, -score, path, name or ''

        rows, size = [], 0
        for (path, name), matches in sorted(grouped.items(), key=rank):
            record = {'path': path, 'symbol': name, 'location': f'{path}:{name}' if name else None,
                      'match_line': matches[0][0], 'snippet': matches[0][1][:120]}
            rendered = json.dumps(record, ensure_ascii=False)
            if rows and (size+len(rendered)+1 > self._max_chars or len(rows) >= 8):
                break
            rows.append(rendered)
            size += len(rendered)+1
        output = '\n'.join(rows)
        if len(rows) < len(grouped):
            output += f'\nShowing {len(rows)} of {len(grouped)} matching functions/modules. Narrow text or directory for more.'
        return output

    @audited_tool
    def submit(self, locations: list[dict]) -> str:
        """Submit the files, classes and functions requiring modification, then stop.

        Args:
            locations: Objects with file (required), class_name and function_name (optional).
        """
        if self._closed:
            raise ValueError("Already submitted. End the response.")
        if not isinstance(locations, list) or not 1 <= len(locations) <= 20:
            raise ValueError("Submit between one and twenty location objects.")
        validated = []
        for location in locations:
            if not isinstance(location, dict) or not isinstance(location.get('file'), str):
                raise ValueError('Use objects such as {"file":"pkg/module.py","class_name":"Parser","function_name":"parse"}.')
            if not self._path(location['file']).is_file():
                raise ValueError("Submit an existing repository-relative file.")
            record = {key: location.get(key) for key in ['file', 'class_name', 'function_name']}
            if any(record[key] is not None and not isinstance(record[key], str) for key in ['class_name', 'function_name']):
                raise ValueError("Class and function names must be strings or null.")
            validated.append(record)
        self._locations, self._closed = validated, True
        self._trace.append({"action": "submit", "params": {"locations": validated}})
        return "Localization recorded. End your response now."

    def get_reward(self) -> float:
        if self._cached_reward is not None:
            return self._cached_reward
        scores = multilevel_scores(self._locations if self._closed else [], self._task['file_changes'])
        reward = sum(scores.values())
        self._cached_reward = reward
        if self._trace_path:
            record = {"task_id": self._task['task_id'], "repo": self._task['repo'],
                      "split": self._task['split'], "reward": reward, "quality": reward,
                      "function_reward": scores['function_f1'], "behavior_reward": 0.0,
                      **scores, "calls": self._calls, "submitted": self._closed,
                      "trace": self._trace, "tool_events": self._tool_events,
                      "reward_protocol": "multilevel_f1"}
            record.update(self._trace_context or {})
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self._trace_path.open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        return reward


def build_prompt(row: dict, budget: int) -> list[dict]:
    instructions = (
        "Locate code requiring modification to address the issue in this Python repository. "
        "Search distinctive issue keywords, then inspect candidate source with read_function or read_lines. "
        "Search returns JSON records containing path, symbol and match_line. "
        "Finish by calling submit with location objects: file is required; class_name and function_name are optional. "
        'For a method use {"file":"pkg/parser.py","class_name":"Parser","function_name":"parse"}. '
        'For a top-level function use {"file":"pkg/utils.py","function_name":"normalize"}. '
        'For a class-level edit use {"file":"pkg/parser.py","class_name":"Parser"}. '
        'For imports, global variables or other file-level changes use {"file":"pkg/utils.py"}. '
        "Use exact existing paths and symbol names from source. Do not submit line numbers. "
        f"You have {budget} inspection calls, followed by submit. Stop after submit. Do not modify files."
    )
    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": f"Issue:\n{row['problem_statement']}"},
    ]
