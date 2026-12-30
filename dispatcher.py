# SPDX-License-Identifier: GPL-3.0-only
import json
import logging
from pathlib import Path

from . import instruction_queue


logger = logging.getLogger(__name__)


def _boolean(data, name, default, filename):
    value = data.get(name, default)
    if isinstance(value, bool):
        return value
    logger.warning("[WorkflowDispatcher] Invalid %s in %s, using default", name, filename)
    return default


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_instruction(text, source_name, apply_lora, direct_output):
    data = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    if not isinstance(data.get("prompt"), str):
        raise ValueError("Missing or invalid prompt")
    folder = data.get("output_folder")
    if not isinstance(folder, str):
        raise ValueError("Missing or invalid output_folder")

    marked = folder.startswith("*")
    if marked:
        folder = folder[1:]
    if not Path(folder).is_absolute() or "\x00" in folder:
        raise ValueError("Expected an absolute output_folder")

    filename = data.get("filename")
    if isinstance(filename, str):
        filename = filename.strip() or None
    elif filename is not None:
        logger.warning("[WorkflowDispatcher] Invalid filename in %s, using default naming", source_name)
        filename = None

    use_lora = _boolean(data, "apply_lora", apply_lora, source_name)
    direct = _boolean(data, "direct_output", marked or direct_output, source_name)
    return use_lora, data["prompt"], "*" + folder if direct else folder, filename


def _join_prompt(prompt, lora_prompt):
    return ", ".join(part for part in (prompt, lora_prompt) if part)


class WorkflowDispatcher:
    CATEGORY = "Workflow Dispatcher"
    FUNCTION = "dispatch"
    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "prompt", "output_folder", "filename")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_before_lora": ("MODEL",),
                "model_after_lora": ("MODEL",),
                "prompt": ("STRING", {"forceInput": True}),
                "lora_prompt": ("STRING", {"forceInput": True}),
                "output_folder": ("STRING", {"forceInput": True}),
                "apply_lora_to_instruction": ("BOOLEAN", {"default": True}),
                "direct_output_for_instruction": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "clip_before_lora": ("CLIP",),
                "clip_after_lora": ("CLIP",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The queue may change between cache evaluation and actual execution.
        return float("nan")

    def dispatch(
        self,
        model_before_lora,
        model_after_lora,
        prompt,
        lora_prompt,
        output_folder,
        apply_lora_to_instruction=True,
        direct_output_for_instruction=True,
        clip_before_lora=None,
        clip_after_lora=None,
    ):
        try:
            candidates = instruction_queue.snapshot(instruction_queue.DATA_DIR)
        except OSError as exc:
            logger.error("[WorkflowDispatcher] Cannot list instructions: %s", exc)
            candidates = []

        for path in candidates:
            try:
                text = instruction_queue.read_instruction(path)
                if text is None:
                    continue
                use_lora, requested_prompt, folder, filename = _parse_instruction(
                    text, path.name, apply_lora_to_instruction, direct_output_for_instruction
                )
            except OSError as exc:
                logger.error("[WorkflowDispatcher] Cannot read %s: %s", path.name, exc)
                continue
            except (ValueError, RecursionError) as exc:
                logger.error("[WorkflowDispatcher] Invalid instruction %s: %s", path.name, exc)
                result = None
            else:
                if use_lora:
                    combined = _join_prompt(requested_prompt, lora_prompt)
                    result = (model_after_lora, clip_after_lora, combined, folder, filename)
                else:
                    result = (model_before_lora, clip_before_lora, requested_prompt, folder, filename)

            # Only the consumer that successfully removes the file can use its result.
            try:
                path.unlink()
            except OSError as exc:
                logger.error("[WorkflowDispatcher] Cannot delete %s: %s", path.name, exc)
                continue
            if result is not None:
                return result

        return model_after_lora, clip_after_lora, _join_prompt(prompt, lora_prompt), output_folder, None
