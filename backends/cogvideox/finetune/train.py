import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FINETUNE_DIR = Path(__file__).resolve().parent

# Avoid a conflict with finetune/datasets when accelerate imports Hugging Face datasets.
sys.path = [
    path
    for path in sys.path
    if Path(path or ".").resolve() != FINETUNE_DIR
]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finetune.models.utils import get_model_cls
from finetune.schemas import Args


def main():
    args = Args.parse_args()
    trainer_cls = get_model_cls(args.model_name, args.training_type)
    trainer = trainer_cls(args)
    trainer.fit()


if __name__ == "__main__":
    main()
