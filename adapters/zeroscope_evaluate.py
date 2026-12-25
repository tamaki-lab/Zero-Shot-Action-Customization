"""Feed saved records to the original ZeroScope evaluation functions."""
import argparse
import importlib
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records-file', type=Path, required=True)
    parser.add_argument('--output-path', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--metrics', nargs='+')
    parser.add_argument('--comet', action='store_true', help='Use the backend original Comet logger')
    args = parser.parse_args(argv)
    text = args.records_file.read_text()
    records = json.loads(text) if args.records_file.suffix == '.json' else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        parser.error('records must be a nonempty JSON array or JSONL stream')
    sys.path.insert(0, str(Path.cwd()))
    native = importlib.import_module('infer.infer')
    metrics = args.metrics or native.EVALUATION_METRICS
    logger = None
    if args.comet:
        factory = importlib.import_module('logger').configure_logger
        logger = factory({'records_file': str(args.records_file), 'metrics': metrics}, 'evaluate', False)
    results = []
    rows = []
    try:
        for index, record in enumerate(records):
            prompt = record.get('prompt') or record.get('generation_prompt')
            if not prompt or not record.get('video_path'):
                raise ValueError('Each record needs video_path and prompt')
            scores = native.run_v2v_eval_subprocess(
                edit_video=Path(record['video_path']), edit_prompt=prompt,
                eval_device=args.device, metrics=metrics,
            )
            results.append({'record': record, 'metrics': scores})
            rows.append({**record, 'prompt': prompt, **scores})
            if logger is not None:
                logger.log_metrics(scores, step=index)
                logger.flush()
        args.output_path.mkdir(parents=True, exist_ok=True)
        output = args.output_path / 'evaluation.json'
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
        native.write_inference_metric_csvs(str(args.output_path), rows)
        if logger is not None:
            logger.log_asset(str(output))
    finally:
        if logger is not None:
            logger.end()


if __name__ == '__main__':
    main()
