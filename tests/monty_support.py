"""Shared by the tests of the harness's code interpreter.

:func:`stand_in` is a module with the names the harness takes from
``pydantic_monty``, so the tests of what the *harness* does with some code run
without Monty (as in CI's mutation job, which installs none). It runs the code
with Python itself, on a thread, so it is no sandbox: only for a test's own code.
The same tests run against the real Monty too, wherever it is installed.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import importlib
import queue
import threading
import traceback
from types import ModuleType, SimpleNamespace
from typing import Any


def monty_available() -> bool:
    """Whether a Monty the harness works with (1.0 or later) is installed."""
    try:
        return not importlib.import_module("pydantic_monty").__version__.startswith("0")
    except ImportError:
        return False


class MontyError(Exception):
    pass


class MontyRuntimeError(MontyError):
    def __init__(self, error: BaseException):
        super().__init__(f"{type(error).__name__}: {error}")
        self._error = error

    def exception(self) -> BaseException:
        return self._error

    def display(self) -> str:
        return "".join(traceback.format_exception(self._error, limit=0))


class MontySyntaxError(MontyRuntimeError):
    pass


class MontyComplete:
    def __init__(self, output: Any):
        self.output = output


class AsyncNameLookupSnapshot:
    pass


class Closed(BaseException):
    """Ends the thread of some code whose session closed."""


class FunctionSnapshot:
    is_os_function = False
    allow_eager_await = False
    call_id = 0

    def __init__(self, session: Session, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
        self.function_name, self.args, self.kwargs = name, args, kwargs
        self._session = session

    async def resume(self, answer: dict[str, Any]) -> Any:
        return await self._session.go_on(answer)


class Session:
    """Runs each piece of code on a thread, which hands over at each call it makes."""

    worker_pid = None

    def __init__(self) -> None:
        self._variables: dict[str, Any] = {}
        self._told: queue.Queue[Any] = queue.Queue()
        self._answers: queue.Queue[Any] = queue.Queue()
        self._thread: threading.Thread | None = None

    async def __aenter__(self) -> Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._answers.put(Closed())
            self._thread.join()

    async def feed_start(self, code: str, *, print_callback: Any) -> Any:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise MontySyntaxError(exc) from None
        self._variables["print"] = lambda *args: print_callback(
            "stdout", " ".join(str(arg) for arg in args) + "\n"
        )
        for name in called(tree):
            if name not in self._variables and not hasattr(builtins, name):
                self._variables[name] = self._function(name)
        self._thread = threading.Thread(target=self._run, args=(tree,), daemon=True)
        self._thread.start()
        return await self._next()

    async def go_on(self, answer: dict[str, Any]) -> Any:
        self._answers.put(answer)
        return await self._next()

    async def _next(self) -> Any:
        while self._told.empty():
            await asyncio.sleep(0.001)
        told = self._told.get()
        if isinstance(told, Exception):
            raise told
        return told

    def _run(self, tree: ast.Module) -> None:
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        try:
            exec(compile(tree, "main.py", "exec"), self._variables)
            value = None
            if last is not None:
                ending = ast.Expression(last.value)
                value = eval(compile(ending, "main.py", "eval"), self._variables)
        except Closed:
            return
        except BaseException as exc:
            self._told.put(MontyRuntimeError(exc))
        else:
            self._told.put(MontyComplete(value))

    def _function(self, name: str) -> Any:
        def function(*args: Any, **kwargs: Any) -> Any:
            self._told.put(FunctionSnapshot(self, name, args, kwargs))
            answer = self._answers.get()
            if isinstance(answer, Closed):
                raise answer
            if "exc_type" in answer:
                raise getattr(builtins, answer["exc_type"])(answer["message"])
            return answer["return_value"]

        return function


def called(tree: ast.Module) -> set[str]:
    """The names ``tree`` calls."""
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


class AsyncMonty:
    def __init__(self, **options: Any):
        self.options = options

    async def __aenter__(self) -> AsyncMonty:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    def checkout(self, **options: Any) -> Session:
        return Session()


def stand_in() -> ModuleType:
    """A module with the names the harness takes from ``pydantic_monty``."""
    module = ModuleType("pydantic_monty")
    names = SimpleNamespace(
        __version__="1.0.0",
        AsyncMonty=AsyncMonty,
        AsyncNameLookupSnapshot=AsyncNameLookupSnapshot,
        MontyComplete=MontyComplete,
        MontyError=MontyError,
        MontyRuntimeError=MontyRuntimeError,
        MontySyntaxError=MontySyntaxError,
    )
    vars(module).update(vars(names))
    return module
