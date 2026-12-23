# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from abc import abstractmethod, ABC
from dataclasses import dataclass
from collections import OrderedDict
from enum import Enum
import importlib.resources
import os
import pathlib
import platform
from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import pandas as pd

import logging
logger: logging.Logger = logging.getLogger('prophet.models')

if TYPE_CHECKING:
    from cmdstanpy import CmdStanMCMC, CmdStanMLE, CmdStanModel
    from typing_extensions import TypedDict, Unpack, type_check_only, final

    @type_check_only
    @final
    class _IStanBackendOptions(TypedDict, total=False):
        newton_fallback: bool

PLATFORM = "win" if platform.platform().startswith("Win") else "unix"

class TrendIndicator(Enum):
    LINEAR = 0
    LOGISTIC = 1
    FLAT = 2

@dataclass
class ModelInputData:
    T: int
    S: int
    K: int
    tau: float
    trend_indicator: int
    y: Sequence[float] | pd.Series  # length T
    t: Sequence[float] | pd.Series  # length T
    cap: Sequence[float] | np.ndarray | pd.Series  # length T
    t_change: Sequence[float] | np.ndarray  # length S
    s_a: Sequence[int] | pd.Series  # length K
    s_m: Sequence[int] | pd.Series  # length K
    X: Sequence[Sequence[float]] | pd.DataFrame  # shape (T, K)
    sigmas: Sequence[float]  # length K

@dataclass
class ModelParams:
    k: float
    m: float
    delta: Sequence[float] | np.ndarray  # length S
    beta: Sequence[float] | np.ndarray  # length K
    sigma_obs: float


class IStanBackend(ABC):
    model: Any
    stan_fit: Any | None
    newton_fallback: bool
    
    def __init__(self) -> None:
        self.model = self.load_model()
        self.stan_fit = None
        self.newton_fallback = True

    def set_options(self, **kwargs: Unpack[_IStanBackendOptions]) -> None:
        """
        Specify model options as kwargs.
         * newton_fallback [bool]: whether to fallback to Newton if L-BFGS fails
        """
        for k, v in kwargs.items():
            if k == 'newton_fallback':
                self.newton_fallback = cast(bool, v)
            else:
                raise ValueError(f'Unknown option {k}')
    
    def cleanup(self) -> None:
        """Clean up temporary files created during model fitting."""
        pass


    @staticmethod
    @abstractmethod
    def get_type() -> str:
        pass

    @abstractmethod
    def load_model(self) -> Any:
        pass

    @abstractmethod
    def fit(
        self,
        stan_init: dict[str, float],
        stan_data: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        pass

    @abstractmethod
    def sampling(
        self,
        stan_init: dict[str, float],
        stan_data: dict[str, Any],
        samples: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        pass


class CmdStanPyBackend(IStanBackend):
    CMDSTAN_VERSION = "2.37.0"

    model: CmdStanModel
    stan_fit: CmdStanMLE | CmdStanMCMC | None
    
    def __init__(self) -> None:
        import cmdstanpy
        # this must be set before super.__init__() for load_model to work on Windows
        local_cmdstan = cast(
            pathlib.Path,
            importlib.resources.files("prophet") / "stan_model" / f"cmdstan-{self.CMDSTAN_VERSION}",
        )
        if local_cmdstan.exists():
            cmdstanpy.set_cmdstan_path(str(local_cmdstan))
            if os.name == "nt":
                tbb_dir = str(local_cmdstan / "stan" / "lib" / "stan_math" / "lib" / "tbb")
                path_entries = os.environ.get("PATH", "").split(os.pathsep)
                tbb_dir_normalized = os.path.normcase(tbb_dir)
                if not any(os.path.normcase(p) == tbb_dir_normalized for p in path_entries):
                    os.environ["PATH"] = os.pathsep.join([tbb_dir, *path_entries])
        super().__init__()

    @staticmethod
    def get_type() -> str:
        return StanBackendEnum.CMDSTANPY.name

    def load_model(self) -> CmdStanModel:
        import cmdstanpy
        model_file = importlib.resources.files("prophet") / "stan_model" / "prophet_model.bin"
        return cmdstanpy.CmdStanModel(exe_file=str(model_file))

    def fit(
        self,
        stan_init: dict[str, float], 
        stan_data: dict[str, Any],
        **kwargs: Any,
    ) -> OrderedDict[str, np.ndarray]:
        if 'inits' not in kwargs and 'init' in kwargs:
            stan_init = self.sanitize_custom_inits(stan_init, kwargs['init'])
            del kwargs['init']

        inits_list, data_list = self.prepare_data(stan_init, stan_data)
        args = dict(
            data=data_list,
            inits=inits_list,
            algorithm='Newton' if cast(float, data_list['T']) < 100 else 'LBFGS',
            iter=int(1e4),
        )
        args.update(kwargs)

        try:
            self.stan_fit = self.model.optimize(**args)
        except RuntimeError as e:
            # Fall back on Newton
            if not self.newton_fallback or args['algorithm'] == 'Newton':
                raise e
            logger.warning('Optimization terminated abnormally. Falling back to Newton.')
            args['algorithm'] = 'Newton'
            self.stan_fit = self.model.optimize(**args)
        params = self.stan_to_dict_numpy(
            self.stan_fit.column_names, self.stan_fit.optimized_params_np)
        for par in params:
            params[par] = params[par].reshape((1, -1))
        return params

    def sampling(
        self,
        stan_init: dict[str, float],
        stan_data: dict[str, Any],
        samples: int,
        **kwargs: Any,
    ) -> OrderedDict[str, np.ndarray]:
        if 'inits' not in kwargs and 'init' in kwargs:
            stan_init = self.sanitize_custom_inits(stan_init, kwargs['init'])
            del kwargs['init']

        inits_list, data_list = self.prepare_data(stan_init, stan_data)
        args = dict(
            data=data_list,
            inits=inits_list,
        )
        if 'chains' not in kwargs:
            kwargs['chains'] = 4
        iter_half = samples // 2
        kwargs['iter_sampling'] = iter_half
        if 'iter_warmup' not in kwargs:
            kwargs['iter_warmup'] = iter_half
        args.update(kwargs)

        self.stan_fit = self.model.sample(**args)
        res = self.stan_fit.draws()
        (samples, c, columns) = res.shape
        res = res.reshape((samples * c, columns))
        params = self.stan_to_dict_numpy(self.stan_fit.column_names, res)

        for par in params:
            # delta and beta are matrices with one row per draw, even when they
            # only have one column. The scalar parameters become 1d arrays.
            if par not in ['delta', 'beta'] and params[par].shape[1] == 1:
                params[par] = params[par].reshape((-1,))

        return params

    def cleanup(self) -> None:
        import cmdstanpy

        if hasattr(self, "stan_fit") and self.stan_fit is not None:
            fit_result: cmdstanpy.CmdStanMLE | cmdstanpy.CmdStanMCMC = self.stan_fit
            to_remove = []

            if hasattr(fit_result, "runset"):  # 1.x
                to_remove = (
                    fit_result.runset.csv_files  # type: ignore
                    + fit_result.runset.diagnostic_files  # type: ignore
                    + fit_result.runset.stdout_files  # type: ignore
                    + fit_result.runset.profile_files  # type: ignore
                )
            else:  # 2.0
                for attr in fit_result._FILE_ATTRS:  # type: ignore
                    val = getattr(fit_result, attr)
                    if val is None:
                        continue
                    if isinstance(val, list):
                        to_remove.extend(val)
                    else:
                        to_remove.append(val)

            for fpath in to_remove:
                if pathlib.Path(fpath).is_file():
                    pathlib.Path(fpath).unlink()

    @staticmethod
    def sanitize_custom_inits(
        default_inits: dict[str, Any],
        custom_inits: dict[str, Any],
    ) -> dict[str, float | Any]:
        """Validate that custom inits have the correct type and shape, otherwise use defaults."""
        sanitized = {}
        for param in ['k', 'm', 'sigma_obs']:
            try:
                sanitized[param] = float(custom_inits[param])
            except Exception:
                sanitized[param] = default_inits[param]
        for param in ['delta', 'beta']:
            # Custom inits may name only some parameters, which cmdstanpy
            # allows, and may arrive as lists, e.g. params loaded from JSON.
            try:
                value = np.asarray(custom_inits[param], dtype=float)
                if value.shape != default_inits[param].shape:
                    value = default_inits[param]
            except Exception:
                value = default_inits[param]
            sanitized[param] = value
        return sanitized

    @staticmethod
    def prepare_data(
        init: dict[str, Any],
        data: dict[str, Any],
    ) -> tuple[dict[str, float | list[float]], dict[str, float | list[float]]]:
        """Converts np.ndarrays to lists that can be read by cmdstanpy."""
        cmdstanpy_data = {
            'T': data['T'],
            'S': data['S'],
            'K': data['K'],
            'tau': data['tau'],
            'trend_indicator': data['trend_indicator'],
            'y': data['y'].tolist(),
            't': data['t'].tolist(),
            'cap': data['cap'].tolist(),
            't_change': data['t_change'].tolist(),
            's_a': data['s_a'].tolist(),
            's_m': data['s_m'].tolist(),
            'X': data['X'].to_numpy().tolist(),
            'sigmas': data['sigmas']
        }

        cmdstanpy_init = {
            'k': init['k'],
            'm': init['m'],
            'delta': init['delta'].tolist(),
            'beta': init['beta'].tolist(),
            'sigma_obs': init['sigma_obs']
        }
        return (cmdstanpy_init, cmdstanpy_data)

    @staticmethod
    def stan_to_dict_numpy(
        column_names: Sequence[str],
        data: np.ndarray,
    ) -> OrderedDict[str, np.ndarray]:
        output: OrderedDict[str, np.ndarray] = OrderedDict()

        prev: str | None = None

        start = 0
        end = 0
        two_dims = len(data.shape) > 1
        for cname in column_names:
            parsed = cname.split(".") if "." in cname else cname.split("[")
            curr = parsed[0]
            if prev is None:
                prev = curr

            if curr != prev:
                if prev in output:
                    raise RuntimeError(
                        "Found repeated column name"
                    )
                if two_dims:
                    output[prev] = np.array(data[:, start:end])
                else:
                    output[prev] = np.array(data[start:end])
                prev = curr
                start = end
            end += 1
        if prev in output:
            raise RuntimeError(
                "Found repeated column name"
            )
        assert prev is not None
        if two_dims:
            output[prev] = np.array(data[:, start:end])
        else:
            output[prev] = np.array(data[start:end])
        return output




class StanBackendEnum(Enum):
    CMDSTANPY = CmdStanPyBackend

    @staticmethod
    def get_backend_class(name: str) -> type[IStanBackend]:
        try:
            return StanBackendEnum[name].value
        except KeyError as e:
            raise ValueError(f"Unknown stan backend: {name}") from e
