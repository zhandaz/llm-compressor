import contextlib
from typing import TYPE_CHECKING

import torch
from compressed_tensors.utils import disable_offloading
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from llmcompressor.core import LifecycleCallbacks, active_session
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.helpers import (
    dispatch_for_sequential,
    get_sequential_targets,
    handle_sequential_oom,
    trace_subgraphs,
)
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import (
    DISABLE_QAC_MODIFIERS,
    DisableQuantization,
    calibration_forward_context,
)

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments

__all__ = ["SequentialPipeline"]


def _print_subgraph_params(
    subgraph,
    model: torch.nn.Module,
    module_name_map: dict[torch.nn.Module, str],
    subgraph_index: int,
    max_params: int = 25,
) -> None:
    params = []
    seen = set()
    for module in subgraph.submodules(model, recurse=True):
        mod_name = module_name_map.get(module)
        if not mod_name:
            continue
        for param_name, param in module.named_parameters(recurse=False):
            full_name = f"{mod_name}.{param_name}" if param_name else mod_name
            if full_name in seen:
                continue
            seen.add(full_name)
            params.append((full_name, tuple(param.shape), str(param.dtype)))

    params.sort(key=lambda x: x[0])
    total_params = len(params)
    print(f"Subgraph {subgraph_index}: params={total_params}")
    for name, shape, dtype in params[:max_params]:
        print(f"  - {name}: shape={shape}, dtype={dtype}")
    if total_params > max_params:
        print(f"  ... {total_params - max_params} more")


@CalibrationPipeline.register("sequential")
class SequentialPipeline(CalibrationPipeline):
    @staticmethod
    @handle_sequential_oom
    def __call__(
        model: torch.nn.Module,
        dataloader: DataLoader,
        dataset_args: "DatasetArguments",
    ):
        """
        Run a sequential data pipeline according to the following steps:

        1. The model is partitioned into subgraphs according to `sequential_targets`
        2. Data passes through each subgraph sequentially. Data is passed through each
            subgraph twice, once to trigger calibration hooks, then a second time in
            order to capture activations after quantization has occurred through hooks.
        3. The intermediate activations between each subgraph are cached and offloaded
            to the cpu between each batch in order to save memory

        This pipeline requires that the model be traceable with respect to data from the
        data loader. This may be an issue for vision models with vision datasets, due
        to specialized input processing in the model.

        In the event that tracing fails, a torch.fx.proxy.TraceError will be raised. A
        model can be made traceable by wrapping the untraceable functions (see
        llmcompressor.transformers.tracing)

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        """
        session = active_session()

        # prepare model for sequential onloading
        onload_device = get_main_device()
        offload_device = torch.device(dataset_args.sequential_offload_device)
        dispatch_for_sequential(model, onload_device, offload_device)

        # prepare to trace subgraphs
        modifiers = session.lifecycle.recipe.modifiers
        sequential_targets = get_sequential_targets(modifiers, model, dataset_args)
        ignore = dataset_args.tracing_ignore

        # trace subgraphs
        sample_input = next(iter(dataloader))
        subgraphs = trace_subgraphs(model, sample_input, sequential_targets, ignore)
        num_subgraphs = len(subgraphs)
        module_name_map = {module: name for name, module in model.named_modules()}
        calibration_start_subgraph = getattr(
            dataset_args, "sequential_calibration_start_subgraph", None
        )

        LifecycleCallbacks.calibration_epoch_start()

        # TODO: remove this to enable quantization aware calibration
        # for GPTQ, AWQ and AutoRound.
        disable_qac = any(
            type(mod).__name__ in DISABLE_QAC_MODIFIERS
            for mod in session.lifecycle.recipe.modifiers
        )

        with contextlib.ExitStack() as stack:
            stack.enter_context(calibration_forward_context(model))
            # Optionally disable quantization
            if not dataset_args.quantization_aware_calibration or disable_qac:
                stack.enter_context(DisableQuantization(model))

            # prepare intermediates cache
            activations = IntermediatesCache.from_dataloader(
                dataloader, onload_device, offload_device
            )

            for subgraph_index, subgraph in enumerate(subgraphs):
                # prepare tqdm description texts
                calib_desc = f"({subgraph_index + 1}/{num_subgraphs}): Calibrating"
                prop_desc = f"({subgraph_index + 1}/{num_subgraphs}): Propagating"

                _print_subgraph_params(
                    subgraph,
                    model,
                    module_name_map,
                    subgraph_index,
                )

                if calibration_start_subgraph is not None:
                    needs_calibration = subgraph_index >= calibration_start_subgraph
                    skip_reason = f"subgraph_index < {calibration_start_subgraph}"
                else:
                    needs_calibration = True
                    skip_reason = ""

                # reduce memory movement by keeping modules onloaded
                with disable_offloading():
                    if needs_calibration:
                        # do a preliminary pass to trigger modifier hooks
                        for batch_idx in tqdm(range(len(dataloader)), desc=calib_desc):
                            inputs = activations.fetch(batch_idx, subgraph.input_names)
                            subgraph.forward(model, **inputs)

                        LifecycleCallbacks.sequential_epoch_end(subgraph)
                    else:
                        tqdm.write(
                            f"({subgraph_index + 1}/{num_subgraphs}): "
                            f"Skipping calibration ({skip_reason})"
                        )

                    # this pass does not trigger modifier hooks
                    # and is only used for capturing outputs of newly compressed modules
                    with HooksMixin.disable_hooks():
                        for batch_idx in tqdm(range(len(dataloader)), desc=prop_desc):
                            inputs = activations.fetch(batch_idx, subgraph.input_names)
                            output = subgraph.forward(model, **inputs)

                            if subgraph_index < num_subgraphs - 1:
                                activations.update(batch_idx, output)
                                activations.delete(batch_idx, subgraph.consumed_names)

            # redundant, finish any remaining compression
            LifecycleCallbacks.calibration_epoch_end()
