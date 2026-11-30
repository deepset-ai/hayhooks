"""
Pipeline module loading utilities.

This module handles loading pipeline wrapper modules as Python packages,
enabling relative imports and proper sys.modules registration for tracing libraries.
"""

import importlib.util
import inspect
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn, get_type_hints

from pydantic import BaseModel

from hayhooks.durable.context import DurableContext
from hayhooks.server.exceptions import PipelineModeError, PipelineModuleLoadError, PipelineWrapperError
from hayhooks.server.logger import log
from hayhooks.server.utils.base_pipeline_wrapper import BasePipelineWrapper
from hayhooks.server.utils.request_headers import accepts_request_headers
from hayhooks.settings import settings

_DURABLE_PARAMETER_COUNT = 2


def load_pipeline_module(pipeline_name: str, dir_path: Path | str, *, package_name: str | None = None) -> ModuleType:
    """
    Load a pipeline module from a directory path.

    The pipeline directory is treated as a Python package, enabling both:
    - Relative imports within the pipeline folder (e.g., `from .helper import func`)
    - Absolute imports from sibling modules (e.g., `from helper import func`), unless
      ``package_name`` is given

    The module is also registered in sys.modules to support tracing libraries
    (e.g., Phoenix/OpenInference) that resolve modules by name.

    Args:
        pipeline_name: Name of the pipeline (used as the package name by default)
        dir_path: Path to the directory containing the pipeline files
        package_name: Private package to load the pipeline under instead of its name. The source
            directory is then not added to ``sys.path``, so only relative imports reach its files.

    Returns:
        The loaded wrapper module

    Raises:
        PipelineModuleLoadError: If the module cannot be loaded (wraps all errors)
        PipelineWrapperError: If required symbols are missing in the loaded module
    """
    log.trace("Loading pipeline module from '{}'", dir_path)

    dir_path = Path(dir_path)
    loader = _PipelineModuleLoader(pipeline_name, dir_path, package_name)
    return loader.load()


def pipeline_modules(pipeline_name: str) -> dict[str, ModuleType]:
    """Return the sys.modules entries of a pipeline package: the package itself and its submodules."""
    return {
        name: module
        for name, module in sys.modules.copy().items()
        if name == pipeline_name or name.startswith(f"{pipeline_name}.")
    }


def unload_pipeline_modules(pipeline_name: str) -> None:
    """
    Remove pipeline modules from sys.modules.

    This should be called when undeploying a pipeline to clean up.

    Args:
        pipeline_name: Name of the pipeline to unload
    """
    for module_name in pipeline_modules(pipeline_name):
        log.debug("Removing module '{}' from sys.modules", module_name)
        sys.modules.pop(module_name, None)


def create_pipeline_wrapper_instance(pipeline_module: ModuleType, *, allow_durable: bool = True) -> BasePipelineWrapper:
    """
    Instantiate a `PipelineWrapper` from a loaded module and verify supported methods.

    Args:
        pipeline_module: The loaded module exposing a `PipelineWrapper` class.
        allow_durable: Whether the caller can host durable wrappers. When ``False``, a durable
            wrapper is rejected before its ``setup()`` runs and again after it.

    Returns:
        An initialized PipelineWrapper instance with capability flags set.

    Raises:
        PipelineModeError: If the wrapper is durable and ``allow_durable`` is ``False``.
        PipelineWrapperError: If instantiation or setup fails, or if no supported run methods are implemented.
    """
    try:
        wrapper_class = pipeline_module.PipelineWrapper
    except AttributeError as error:
        msg = f"Failed to create pipeline wrapper instance: {error}"
        raise PipelineWrapperError(msg) from error
    return initialize_wrapper(wrapper_class, allow_durable=allow_durable)


def initialize_wrapper(wrapper_class: type[BasePipelineWrapper], *, allow_durable: bool = True) -> BasePipelineWrapper:
    """Construct, set up and validate a wrapper from either a loaded module or an application package."""
    if not allow_durable:
        reject_durable_wrapper(wrapper_class)

    try:
        pipeline_wrapper = wrapper_class()
    except Exception as e:
        error_msg = "Failed to create pipeline wrapper instance: " + str(e)
        if settings.show_tracebacks:
            error_msg += f"\n{traceback.format_exc()}"
        raise PipelineWrapperError(error_msg) from e

    try:
        pipeline_wrapper.setup()
    except Exception as e:
        error_msg = "Failed to call setup() on pipeline wrapper instance: " + str(e)
        if settings.show_tracebacks:
            error_msg += f"\n{traceback.format_exc()}"
        raise PipelineWrapperError(error_msg) from e

    if not allow_durable:
        reject_durable_wrapper(pipeline_wrapper)

    # Set implementation flags for each supported method
    _set_method_implementation_flags(pipeline_wrapper)

    # Validate at least one run method is implemented
    _validate_run_methods(pipeline_wrapper)

    return pipeline_wrapper


class _PipelineModuleLoader:
    """
    Internal class to manage the lifecycle of loading a pipeline module.

    Handles sys.path management, module creation, and cleanup on failure.
    """

    def __init__(self, pipeline_name: str, dir_path: Path, package_name: str | None = None):
        self.pipeline_name = pipeline_name
        self.dir_path = dir_path.resolve()
        self.dir_path_str = str(self.dir_path)
        self.parent_dir_str = str(self.dir_path.parent)
        # Private packages resolve imports through their package only, never sys.path.
        self.uses_sys_path = package_name is None

        # Module names
        self.package_name = package_name or pipeline_name
        self.wrapper_module_name = f"{self.package_name}.pipeline_wrapper"

        # Cleanup tracking
        self._path_added = False
        self._modules_registered: list[str] = []

    def load(self) -> ModuleType:
        try:
            self._check_wrapper_exists()
            self._clear_existing_modules()
            if self.uses_sys_path:
                self._add_parent_to_sys_path()
            self._create_package_module()

            wrapper_module = self._load_wrapper_module()
            self._validate_wrapper_module(wrapper_module)

            return wrapper_module

        except Exception as e:
            self._cleanup_on_failure()
            self._raise_load_error(e)

    def _check_wrapper_exists(self) -> None:
        wrapper_path = self.dir_path / "pipeline_wrapper.py"
        if not wrapper_path.exists():
            msg = f"Required file '{wrapper_path}' not found"
            raise PipelineModuleLoadError(msg)

    def _clear_existing_modules(self) -> None:
        unload_pipeline_modules(self.package_name)

    def _add_parent_to_sys_path(self) -> None:
        if self.parent_dir_str not in sys.path:
            sys.path.insert(0, self.parent_dir_str)
            self._path_added = True
            log.debug("Added '{}' to sys.path", self.parent_dir_str)

    def _create_package_module(self) -> None:
        init_path = self.dir_path / "__init__.py"
        package_spec = None

        if init_path.exists():
            package_spec = importlib.util.spec_from_file_location(
                self.package_name,
                init_path,
                submodule_search_locations=[self.dir_path_str],
            )
            if package_spec is None:
                msg = f"Failed to create package spec for '{self.pipeline_name}'"
                raise PipelineModuleLoadError(msg)
            package_module = importlib.util.module_from_spec(package_spec)
        else:
            package_module = ModuleType(self.package_name)

        # Set package attributes
        package_module.__path__ = [self.dir_path_str]
        package_module.__package__ = self.package_name
        package_module.__file__ = str(init_path) if init_path.exists() else None

        # Register BEFORE executing __init__.py so its relative imports resolve to this package
        sys.modules[self.package_name] = package_module
        self._modules_registered.append(self.package_name)
        log.debug("Created package module '{}' with __path__={}", self.package_name, package_module.__path__)

        if package_spec is not None and package_spec.loader is not None:
            package_spec.loader.exec_module(package_module)

    def _load_wrapper_module(self) -> ModuleType:
        wrapper_path = self.dir_path / "pipeline_wrapper.py"

        wrapper_spec = importlib.util.spec_from_file_location(
            self.wrapper_module_name,
            wrapper_path,
            submodule_search_locations=[],
        )
        if wrapper_spec is None or wrapper_spec.loader is None:
            msg = f"Failed to load pipeline module '{self.pipeline_name}' - module loader not available"
            raise PipelineModuleLoadError(msg)

        wrapper_module = importlib.util.module_from_spec(wrapper_spec)
        wrapper_module.__package__ = self.package_name

        # Register BEFORE exec_module to enable self-references and tracing
        sys.modules[self.wrapper_module_name] = wrapper_module
        self._modules_registered.append(self.wrapper_module_name)

        wrapper_spec.loader.exec_module(wrapper_module)
        log.debug("Loaded module '{}' and registered in sys.modules", self.wrapper_module_name)

        return wrapper_module

    def _validate_wrapper_module(self, wrapper_module: ModuleType) -> None:
        if not hasattr(wrapper_module, "PipelineWrapper"):
            msg = f"Module '{self.pipeline_name}' does not define a 'PipelineWrapper' class"
            raise PipelineWrapperError(msg)

    def _cleanup_on_failure(self) -> None:
        for mod_name in self._modules_registered:
            if mod_name in sys.modules:
                del sys.modules[mod_name]

        if self._path_added and self.parent_dir_str in sys.path:
            sys.path.remove(self.parent_dir_str)

    def _raise_load_error(self, original_error: Exception) -> NoReturn:
        log.opt(exception=True).error("Error loading pipeline module: {}", original_error)
        error_msg = f"Failed to load pipeline module '{self.pipeline_name}' - {original_error!s}"

        if settings.show_tracebacks:
            error_msg += f"\n{traceback.format_exc()}"

        raise PipelineModuleLoadError(error_msg) from original_error


def _set_method_implementation_flags(pipeline_wrapper: BasePipelineWrapper) -> None:
    """
    Set implementation flags and validate request-header declarations on supported run methods.

    Args:
        pipeline_wrapper: The wrapper instance to annotate with flags.
    """
    methods_to_check = [
        ("_is_run_api_implemented", "run_api"),
        ("_is_run_api_async_implemented", "run_api_async"),
        ("_is_run_chat_completion_implemented", "run_chat_completion"),
        ("_is_run_chat_completion_async_implemented", "run_chat_completion_async"),
        ("_is_run_response_implemented", "run_response"),
        ("_is_run_response_async_implemented", "run_response_async"),
        ("_is_run_file_upload_implemented", "run_file_upload"),
        ("_is_run_durable_implemented", "run_durable"),
        ("_is_run_durable_async_implemented", "run_durable_async"),
    ]

    for attr_name, method_name in methods_to_check:
        is_implemented = _is_method_overridden(pipeline_wrapper, method_name)
        if is_implemented and method_name != "run_file_upload":
            accepts_request_headers(getattr(pipeline_wrapper, method_name))
        setattr(pipeline_wrapper, attr_name, is_implemented)
        log.debug("pipeline_wrapper.{}: {}", attr_name, is_implemented)


def is_durable_wrapper(pipeline_wrapper: BasePipelineWrapper | type[BasePipelineWrapper]) -> bool:
    """Whether a wrapper class or instance implements ``run_durable`` or ``run_durable_async``."""
    return _is_method_overridden(pipeline_wrapper, "run_durable") or _is_method_overridden(
        pipeline_wrapper, "run_durable_async"
    )


def durable_owner_dependency(pipeline_wrapper: BasePipelineWrapper) -> Callable[..., Any] | None:
    """Return the wrapper's ``durable_owner_id`` override, the owner dependency of its durable routes, or ``None``."""
    return pipeline_wrapper.durable_owner_id if _is_method_overridden(pipeline_wrapper, "durable_owner_id") else None


def reject_durable_wrapper(pipeline_wrapper: BasePipelineWrapper | type[BasePipelineWrapper]) -> None:
    """
    Reject a wrapper class or instance that implements a durable run method.

    Raises:
        PipelineModeError: If ``run_durable`` or ``run_durable_async`` is overridden.
    """
    if is_durable_wrapper(pipeline_wrapper):
        msg = (
            "Durable pipeline wrappers cannot be deployed through live deployment; "
            "set HAYHOOKS_DURABLE_MODE=true to serve them from the pipelines directory at startup"
        )
        raise PipelineModeError(msg)


def _is_method_overridden(pipeline_wrapper: BasePipelineWrapper | type[BasePipelineWrapper], method_name: str) -> bool:
    """
    Check if a method is overridden in the wrapper compared to the base class.

    Args:
        pipeline_wrapper: The wrapper instance or class to check.
        method_name: The method name to check (e.g., "run_api").

    Returns:
        True if the method is overridden, False otherwise.
    """
    wrapper_method = getattr(pipeline_wrapper, method_name, None)
    base_method = getattr(BasePipelineWrapper, method_name, None)

    if wrapper_method is None or base_method is None:
        return False

    # Compare the underlying function objects
    wrapper_func = getattr(wrapper_method, "__func__", wrapper_method)
    base_func = getattr(base_method, "__func__", base_method)

    return wrapper_func is not base_func


def _validate_run_methods(pipeline_wrapper: BasePipelineWrapper) -> None:
    """
    Validate that at least one run method is implemented.

    Args:
        pipeline_wrapper: The wrapper instance to validate.

    Raises:
        PipelineWrapperError: If no run methods are implemented.
    """
    has_run_method = any(
        [
            pipeline_wrapper._is_run_api_implemented,
            pipeline_wrapper._is_run_api_async_implemented,
            pipeline_wrapper._is_run_chat_completion_implemented,
            pipeline_wrapper._is_run_chat_completion_async_implemented,
            pipeline_wrapper._is_run_response_implemented,
            pipeline_wrapper._is_run_response_async_implemented,
            pipeline_wrapper._is_run_durable_implemented,
            pipeline_wrapper._is_run_durable_async_implemented,
        ]
    )

    if not has_run_method:
        msg = (
            "At least one of run_api, run_api_async, run_chat_completion, "
            "run_chat_completion_async, run_response, or run_response_async must be implemented; "
            "durable wrappers may implement run_durable or run_durable_async"
        )
        raise PipelineWrapperError(msg)

    if not (pipeline_wrapper._is_run_durable_implemented or pipeline_wrapper._is_run_durable_async_implemented):
        if _is_method_overridden(pipeline_wrapper, "durable_owner_id"):
            message = "durable_owner_id requires run_durable or run_durable_async"
            raise PipelineWrapperError(message)
        return
    if pipeline_wrapper._is_run_durable_implemented == pipeline_wrapper._is_run_durable_async_implemented:
        message = "exactly one of run_durable or run_durable_async must be implemented"
        raise PipelineWrapperError(message)
    if not isinstance(pipeline_wrapper.durable_revision, str) or not pipeline_wrapper.durable_revision.strip():
        message = "durable wrappers require a non-empty durable_revision"
        raise PipelineWrapperError(message)
    if pipeline_wrapper.durable_resume_model is not None and (
        not isinstance(pipeline_wrapper.durable_resume_model, type)
        or not issubclass(pipeline_wrapper.durable_resume_model, BaseModel)
    ):
        message = "durable_resume_model must be a Pydantic model class or None"
        raise PipelineWrapperError(message)

    inspect_durable_runner(pipeline_wrapper)


def inspect_durable_runner(
    pipeline_wrapper: BasePipelineWrapper,
) -> tuple[Callable[[DurableContext, BaseModel], object], type[BaseModel], type[BaseModel] | None]:
    """
    Validate a durable wrapper's run method and return it with its request and result models.

    The result model is the method's return annotation when that is a Pydantic model, else ``None``.

    Raises:
        PipelineWrapperError: If the method signature or its annotations are not a valid durable runner.
    """
    method = (
        pipeline_wrapper.run_durable_async
        if pipeline_wrapper._is_run_durable_async_implemented
        else pipeline_wrapper.run_durable
    )
    signature = inspect.signature(method)
    if len(signature.parameters) != _DURABLE_PARAMETER_COUNT or any(
        parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in signature.parameters.values()
    ):
        message = "durable methods require exactly two positional arguments: context and request"
        raise PipelineWrapperError(message)
    try:
        hints = get_type_hints(method)
    except (NameError, TypeError) as error:
        message = "durable method annotations must resolve"
        raise PipelineWrapperError(message) from error
    parameters = tuple(signature.parameters)
    if hints.get(parameters[0]) is not DurableContext:
        message = "the durable context parameter must be annotated DurableContext"
        raise PipelineWrapperError(message)
    request_model = hints.get(parameters[1])
    if not isinstance(request_model, type) or not issubclass(request_model, BaseModel):
        message = "the durable request parameter must be a Pydantic model"
        raise PipelineWrapperError(message)
    result_model = hints.get("return")
    return (
        method,
        request_model,
        (result_model if isinstance(result_model, type) and issubclass(result_model, BaseModel) else None),
    )
