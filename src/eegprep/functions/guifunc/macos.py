"""macOS Objective-C runtime helpers for activating the Cocoa application."""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from typing import Any


def activate_application(app: Any) -> None:
    """Bring the current process to the front on macOS Cocoa."""
    if app is None or not hasattr(app, "platformName") or app.platformName() != "cocoa":
        return
    runtime = _macos_objc_runtime()
    if runtime is None:
        return
    _objc_msg_send(runtime, None, ctypes.c_bool)(
        _macos_shared_application(runtime),
        _objc_selector(runtime, "activateIgnoringOtherApps:"),
        True,
    )


def _macos_shared_application(runtime: tuple[Any, Any, Any]) -> Any:
    return _objc_msg_send(runtime, ctypes.c_void_p)(
        _objc_class(runtime, "NSApplication"),
        _objc_selector(runtime, "sharedApplication"),
    )


def _macos_objc_runtime() -> tuple[Any, Any, Any] | None:
    if sys.platform != "darwin":
        return None
    try:
        objc_path = ctypes.util.find_library("objc")
        foundation_path = ctypes.util.find_library("Foundation")
        if objc_path is None or foundation_path is None:
            return None
        objc = ctypes.cdll.LoadLibrary(objc_path)
        foundation = ctypes.cdll.LoadLibrary(foundation_path)
    except Exception:
        return None
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    foundation.CFStringCreateWithCString.restype = ctypes.c_void_p
    foundation.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    foundation.CFRelease.restype = None
    foundation.CFRelease.argtypes = [ctypes.c_void_p]
    return ctypes, objc, foundation


def _objc_class(runtime: tuple[Any, Any, Any], name: str) -> Any:
    _ctypes, objc, _foundation = runtime
    return objc.objc_getClass(name.encode("utf-8"))


def _objc_selector(runtime: tuple[Any, Any, Any], name: str) -> Any:
    _ctypes, objc, _foundation = runtime
    return objc.sel_registerName(name.encode("utf-8"))


def _objc_msg_send(runtime: tuple[Any, Any, Any], restype: Any, *argtypes: Any) -> Any:
    ctypes_mod, objc, _foundation = runtime
    prototype = ctypes_mod.CFUNCTYPE(restype, ctypes_mod.c_void_p, ctypes_mod.c_void_p, *argtypes)
    return prototype(("objc_msgSend", objc))
