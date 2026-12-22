# Copyright (c) 2026 Massachusetts Institute of Technology
# SPDX-License-Identifier: MIT
# pyright: reportUnnecessaryTypeIgnoreComment=false
import dataclasses
import functools
import inspect
from typing import Any, Callable, TypeVar, Union, cast

import pydantic as _pyd

_T = TypeVar("_T", bound=Callable[..., Any])

__all__ = ["validates_with_pydantic"]


if _pyd.__version__ >= "2.0":  # pragma: no cover
    _default_parser = _pyd.validate_call(
        config={"arbitrary_types_allowed": True},
        validate_return=False,  # type: ignore
    )
else:  # pragma: no cover
    _default_parser = _pyd.validate_arguments(
        config={"arbitrary_types_allowed": True, "validate_return": False}  # type: ignore
    )


def _constructor_as_fn(cls: Any) -> Any:
    """Makes a shim around a class constructor so that it is compatible with pydantic validation.

    Notes
    -----
    `pydantic.validate_call` mishandles class constructors; it expects that
    `cls`/`self` should be passed explicitly to the constructor. This shim
    corrects that.
    """

    sig = inspect.signature(cls)
    defaults = {
        p: v.default
        for p, v in sig.parameters.items()
        # a positional-only name can also be a key of `**kwargs`
        if v.default is not v.empty and v.kind is not v.POSITIONAL_ONLY
    }

    # `updated=()`: `cls.__dict__` must not be copied, as it can define a
    # `__signature__` descriptor (e.g. on pydantic dataclasses)
    @functools.wraps(cls, updated=())
    def wrapper_function(*args, **kwargs):
        # pydantic passes unspecified defaults along. The constructor must apply its
        # own, as a signature can show a placeholder such as `<factory>`
        kwargs = {
            k: v for k, v in kwargs.items() if k not in defaults or v is not defaults[k]
        }
        return cls(*args, **kwargs)

    # The types are those of the constructor's parameters. In a case like:
    # class A:
    #   x: int
    #   def __init__(self, y: int): ...
    #
    #  y will not be in cls.__annotations__ but it is in the signature.
    annotations = {}

    for p, v in sig.parameters.items():
        annotation = v.annotation
        if isinstance(annotation, dataclasses.InitVar):
            annotation = annotation.type
        if annotation is not v.empty:
            annotations[p] = annotation
    wrapper_function.__annotations__ = annotations

    return wrapper_function


def _get_signature(x: Any) -> Union[None, inspect.Signature]:
    try:
        return inspect.signature(x)
    except Exception:
        return None


def pydantic_parser(target: _T, *, parser: Callable[[_T], _T] = _default_parser) -> _T:
    """A target-wrapper that adds pydantic parsing to the target.

    This can be passed to `instantiate` as a `_target_wrapper_` to add pydantic parsing
    to the (recursive) instantiation of the target.

    Parameters
    ----------
    target : Callable

    parser : Type[pydantic.validate_arguments], optional
        A configured instance of pydantic's validation decorator.

        The default validator that we provide specifies:
           - arbitrary_types_allowed: True

    Examples
    --------
    .. code-block:: python

       from hydra_zen import builds, instantiate
       from hydra_zen.third_party.pydantic import pydantic_parser

       from pydantic import PositiveInt

       def f(x: PositiveInt): return x

       good_conf = builds(f, x=10)
       bad_conf = builds(f, x=-3)

    >>> instantiate(good_conf, _target_wrapper_=pydantic_parser)
    10
    >>> instantiate(bad_conf, _target_wrapper_=pydantic_parser)
    ValidationError: 1 validation error for f (...)

    This also enables type conversion / parsing. E.g. Hydra can
    only produce lists from the CLI, but this parsing layer can
    convert them based on the annotated type. (Note: this only
    works for pydantic v2 and higher.)

    >>> def g(x: tuple): return x
    >>> conf = builds(g, x=[1, 2, 3])
    >>> instantiate(conf, _target_wrapper_=pydantic_parser)
    (1, 2, 3)
    """
    if inspect.isbuiltin(target):
        return cast(_T, target)

    if isinstance(target, type) and issubclass(target, _pyd.BaseModel):
        # this already applies pydantic parsing
        return cast(_T, target)

    if not (_get_signature(target)):
        return cast(_T, target)

    if inspect.isclass(target):
        return cast(_T, parser(_constructor_as_fn(target)))

    return parser(target)


def validates_with_pydantic(
    obj: _T, *, validator: Callable[[_T], _T] = _default_parser
) -> _T:
    """
    .. deprecated:: 0.13.0

       Use `hydra_zen.third_party.pydantic.pydantic_parser` instead.
    """
    return pydantic_parser(obj, parser=validator)
