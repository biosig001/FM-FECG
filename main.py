import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from flow_matching import FlowMatching, FlowMatchingHP
from conf.config import cfg
import utils.file_util as fu
from utils.dataset import FECGDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FM-FECG flow-matching pipeline")
    parser.add_argument("--train", action="store_true", help="Run training before evaluation.")
    parser.add_argument("--device", default=None, help="Override device, e.g. 'cpu' or 'cuda'.")
    parser.add_argument("--seg-len", type=int, default=1000, help="Segment length fed to the model.")
    parser.add_argument(
        "--method-params",
        type=str,
        default=None,
        metavar="KEY=VALUE,...",
        help=(
            "Flow-specific hyperparameter overrides. "
            "Accepts JSON (e.g. '{\"epochs\": 50}') or comma-separated key=value pairs "
            "(e.g. 'epochs=50,batch_size=64')."
        ),
    )
    return parser.parse_args()


def build_dataset(config, *, train=None) -> FECGDataset:
    aecg_channel = config.aecg_channel
    if not isinstance(aecg_channel, list):
        aecg_channel = [aecg_channel]
    if train is None:
        train = config.train
    return FECGDataset(
        config,
        train=train,
        seg_len=config.seg_len,
        fs=config.fs,
        test_idx=config.test_idx,
        aecg_channel=aecg_channel,
    )


def setup_config(config, args):
    config.train = args.train
    config.seg_len = args.seg_len
    config.model_file = fu.get_or_create_path(config.RESULT + "/model/flow")
    return config


def _convert_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if value.startswith("0") and value != "0" and not value.startswith("0."):
            return value
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_method_params_param(raw: Optional[str]) -> Dict[str, Any]:
    if raw is None:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        entries = {}
        for pair in raw.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise SystemExit(f"无效的方法参数 '{pair}'。请使用key=value格式或提供JSON对象。")
            key, value = pair.split("=", 1)
            key = key.strip()
            if not key:
                raise SystemExit("方法参数键不能为空。")
            entries[key] = _convert_scalar(value.strip())
        return entries
    else:
        if not isinstance(parsed, dict):
            raise SystemExit("--method-params 参数必须是JSON对象或key=value形式。")
        return parsed


def apply_hp_overrides(hp: FlowMatchingHP, overrides: Dict[str, Any]) -> FlowMatchingHP:
    unknown = []
    for key, value in overrides.items():
        if hasattr(hp, key):
            setattr(hp, key, value)
        else:
            unknown.append(key)
    if unknown:
        names = ", ".join(unknown)
        raise SystemExit(f"未知的flow超参数: {names}")
    return hp


def run_cross_validation(baseline, config):
    import utils.data_util as du

    data_list = du.get_namelist()
    method_params = baseline.get_params()

    print(f"\n开始运行交叉验证，共 {len(data_list)} 折\n")
    for test_idx in range(len(data_list)):
        print(f"{'='*60}")
        print(f"第 {test_idx + 1}/{len(data_list)} 折: {data_list[test_idx]}")
        print(f"{'='*60}")

        config.test_idx = test_idx
        original_channels = list(config.aecg_channel) if isinstance(config.aecg_channel, list) else [config.aecg_channel]

        if config.train:
            print("训练中...")
            config.aecg_channel = original_channels
            train_dataset = build_dataset(config, train=True)
            test_dataset = build_dataset(config, train=False)
            baseline.train(train_dataset, test_dataset)

        print("测试中...")
        max_pcc = -1
        best_channel = 0
        best_result = None

        for aecg_channel in [0, 1, 2, 3]:
            config.aecg_channel = [aecg_channel]
            test_dataset = build_dataset(config, train=False)
            results = baseline.test(test_dataset)

            if results["pcc"] > max_pcc:
                max_pcc = results["pcc"]
                best_channel = aecg_channel
                best_result = results



        result_record = {
            "db": config.db,
            "channel": best_channel,
            "name": data_list[test_idx],
            **best_result,
        }
        if method_params is not None:
            if hasattr(method_params, "sigma_peak"):
                result_record["sigma_peak"] = method_params.sigma_peak

        config.aecg_channel = original_channels

    return 


def main() -> None:
    args = parse_args()
    config = cfg().clone()
    method_overrides = parse_method_params_param(args.method_params)

    config = setup_config(config, args)

    print(f"\n{'='*60}")
    print("FECG提取 - FLOW 方法")
    print(f"{'='*60}")
    print(f"模型保存路径: {config.model_file}")
    print(f"训练模式: {'是' if args.train else '否'}")
    print(f"设备: {args.device if args.device else 'auto'}")
    if method_overrides:
        print(f"方法参数覆盖: {method_overrides}")
    print(f"{'='*60}\n")

    hp = apply_hp_overrides(FlowMatchingHP(), method_overrides)
    baseline = FlowMatching(config=config, device=args.device, hp=hp)

    try:
        run_cross_validation(baseline, config)
    except NotImplementedError as exc:
        print(f"错误: {str(exc)}")
        sys.exit(1)
    except Exception as exc:
        print(f"运行出错: {str(exc)}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
