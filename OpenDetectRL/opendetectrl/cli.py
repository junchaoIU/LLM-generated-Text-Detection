"""统一 CLI；不隐式安装依赖、提交集群作业或发布结果。"""

import argparse
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

from opendetectrl.core.specs import ExperimentSpec
from opendetectrl.experiments.artifacts import canonical
from opendetectrl.experiments.config import load_config, redact_message


def parser():
    cli = argparse.ArgumentParser(
        prog="opendetectrl", description="OpenDetectRL 文本检测实验工具链"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="列出原生方法、外部适配及准备状态")
    doctor = commands.add_parser("doctor", help="仅检查依赖、配置和本地缓存，不下载")
    doctor.add_argument("config", nargs="?")
    for name in (
        "build",
        "attack",
        "train",
        "calibrate",
        "detect",
        "evaluate",
        "watermark",
        "attribution",
        "fewshot",
        "incremental",
    ):
        command = commands.add_parser(name, help="执行显式配置的 " + name + " 任务")
        command.add_argument("config")
        command.add_argument("--output-dir")
        command.add_argument("--dry-run", action="store_true", help="只验证配置，不执行任务")
        if name == "detect":
            command.add_argument("--text", action="append", help="直接输入无标签文本；可重复指定")
    report = commands.add_parser("report", help="从已保存结果生成离线报告")
    report.add_argument("input")
    report.add_argument("--output", default="report.html")
    report.add_argument("--plots", action="store_true")
    report.add_argument("--submission", help="本地导出排行榜提交包，不上传")
    serve = commands.add_parser("serve", help="本地 Web UI，共用实验运行器")
    serve.add_argument("--root", default="runs")
    serve.add_argument("--port", type=int, default=8000)
    return cli


def doctor(spec=None):
    report = {"dependencies": {}, "models": [], "validation_status": "unverified"}
    for module in (
        "torch",
        "transformers",
        "yaml",
        "textattack",
        "watermark",
        "matplotlib",
        "fastapi",
        "accelerate",
    ):
        try:
            report["dependencies"][module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            report["dependencies"][module] = False
    if spec is not None:
        from opendetectrl.core.model_manager import ModelManager

        manager = ModelManager()
        for component in spec.detectors + spec.attackers:
            if component.model:
                model = replace(component.model, local_files_only=True)
                try:
                    report["models"].append(
                        {"component": component.name, "status": "ready", **manager.check(model)}
                    )
                except Exception as error:
                    report["models"].append(
                        {
                            "component": component.name,
                            "status": "needs_setup",
                            "reason": redact_message(error),
                        }
                    )
        report["config_valid"] = True
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "list":
            from opendetectrl import list_attackers, list_detectors
            from opendetectrl.integrations.catalog import method_catalog

            print(
                canonical(
                    {
                        "native_detectors": list_detectors(),
                        "native_attacks": list_attackers(),
                        "integrations": method_catalog(),
                    }
                )
            )
        elif args.command == "doctor":
            print(canonical(doctor(load_config(args.config) if args.config else None)))
        elif args.command == "report":
            from opendetectrl.reporting.html import export_submission, render_report

            value = json.loads(Path(args.input).read_text(encoding="utf-8"))
            Path(args.output).write_text(render_report(value), encoding="utf-8")
            if args.plots:
                from opendetectrl.reporting.plots import plot_report

                plot_report(value, Path(args.output).parent / "plots")
            if args.submission:
                export_submission(value, args.submission)
        elif args.command == "serve":
            import uvicorn
            from opendetectrl.server.app import create_app

            uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port)
        else:
            config = load_config(args.config).to_dict()
            config["task"] = args.command
            if args.output_dir:
                config["output_dir"] = args.output_dir
            spec = ExperimentSpec.from_dict(config)
            if args.dry_run:
                print(canonical(spec.to_dict()))
            else:
                from opendetectrl.experiments import ExperimentRunner

                runner = ExperimentRunner(spec)
                if args.command == "detect" and args.text:
                    from opendetectrl.datasets.base import DatasetSample

                    result = runner.run(
                        {
                            "test": [
                                DatasetSample(text, -1, metadata={"unlabeled": True})
                                for text in args.text
                            ]
                        }
                    )
                else:
                    result = runner.run()
                print(
                    canonical(
                        {
                            "run_id": result["run_id"],
                            "output_dir": spec.output_dir,
                            "states": {
                                name: entry.get("status", "unknown")
                                for name, entry in result["results"].items()
                            },
                        }
                    )
                )
                return int(
                    any(
                        entry.get("status") in ("fail", "needs_setup")
                        for entry in result["results"].values()
                    )
                )
    except Exception as error:
        print(redact_message(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
