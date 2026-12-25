"""
CLIP similarity computation utility
Compute the similarity between the Target Verb and the Verb Dictionary and return softmax-normalized weights

As backends, supports both CLIP from HuggingFace `transformers` and
OpenCLIP from mlfoundations (`open_clip_torch`).
The following arguments are used depending on the backend:

  - "hf"      : Specify a HuggingFace Hub ID in model_name
                Example: "openai/clip-vit-base-patch32"
  - "openclip": Specify the OpenCLIP architecture name in model_name,
                and the tag of the pretrained weights in pretrained
                Example: model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"
"""

import argparse
from typing import Dict, List, Literal, Optional

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


# Available backends
ClipBackend = Literal["hf", "openclip"]

# Default model per backend
_DEFAULT_HF_MODEL = "openai/clip-vit-base-patch32"
_DEFAULT_OPENCLIP_MODEL = "ViT-L-14"
_DEFAULT_OPENCLIP_PRETRAINED = "openai"


class ClipSimilarityCalculator:
    """Class for computing text-to-text similarity using CLIP"""

    def __init__(
        self,
        clip_model=None,
        device: str = "cuda",
        model_name: Optional[str] = None,
        backend: ClipBackend = "hf",
        pretrained: Optional[str] = None,
    ):
        """
        Args:
            clip_model: Already-loaded CLIP model (if None, loaded according to backend and
                model_name). Expected to be a `transformers.CLIPModel` instance for the
                HF backend and an `open_clip` model instance for the OpenCLIP
                backend.
            device: Computation device
            model_name: Name of the CLIP model to use. If None, the default for each
                backend is used.
            backend: "hf" or "openclip"
            pretrained: Tag of the pretrained weights for the OpenCLIP backend
                (e.g. "laion2b_s34b_b79k", "openai"). Ignored for the HF backend.
        """
        self.device = device
        self.backend = backend

        # Fall back to the default model name of each backend
        if model_name is None:
            model_name = (
                _DEFAULT_HF_MODEL if backend == "hf" else _DEFAULT_OPENCLIP_MODEL
            )
        self.model_name = model_name
        self.pretrained = pretrained

        if backend == "hf":
            self._init_hf(clip_model)
        elif backend == "openclip":
            self._init_openclip(clip_model)
        else:
            raise ValueError(
                f"Unsupported clip backend: {backend!r} (expected 'hf' or 'openclip')"
            )

    # -------------------------- backend init --------------------------

    def _init_hf(self, clip_model):
        """Initialize CLIP from HuggingFace `transformers`"""
        if clip_model is not None:
            self.clip_model = clip_model
        else:
            self.clip_model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        # The processor, which handles tokenization/normalization, is always obtained via from_pretrained
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.tokenizer = None  # Not used in the HF backend
        self.clip_model.eval()

    def _init_openclip(self, clip_model):
        """Initialize an OpenCLIP (`open_clip_torch`) model"""
        # open_clip may not be installed in the environment of users who use only
        # the HF backend, so import it lazily when it becomes necessary.
        try:
            import open_clip  # type: ignore
        except ImportError as e:
            raise ImportError(
                "OpenCLIP backend requires open_clip_torch. "
                "Please run `pip install open_clip_torch`."
            ) from e

        # OpenCLIP requires a pretrained tag
        pretrained = self.pretrained or _DEFAULT_OPENCLIP_PRETRAINED

        if clip_model is not None:
            self.clip_model = clip_model
        else:
            # create_model_and_transforms returns (model, train_preprocess, val_preprocess)
            self.clip_model, _, _ = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=pretrained,
                device=self.device,
            )
        self.tokenizer = open_clip.get_tokenizer(self.model_name)
        self.processor = None  # Not used in the OpenCLIP backend
        self.clip_model.eval()

    # -------------------------- encode --------------------------

    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """
        Encode multiple texts with CLIP

        Args:
            texts: List of texts to encode

        Returns:
            torch.Tensor: L2-normalized text embeddings (batch_size, embedding_dim)
        """
        if self.backend == "hf":
            # HF: tokenize with processor → get_text_features
            inputs = self.processor(
                text=texts, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                text_features = self.clip_model.get_text_features(**inputs)
        else:
            # OpenCLIP: tokenize with tokenizer → encode_text
            tokens = self.tokenizer(texts).to(self.device)
            with torch.no_grad():
                text_features = self.clip_model.encode_text(tokens)

        # L2 normalization (the standard CLIP method)
        text_features = F.normalize(text_features, p=2, dim=1)

        return text_features

    # -------------------------- similarity --------------------------

    def calculate_similarities(
        self, target_verb: str, verb_dictionary: List[str], temperature: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute the similarity between the Target Verb and the Verb Dictionary and return softmax-normalized weights

        Args:
            target_verb: Target verb
            verb_dictionary: List of the verb dictionary
            temperature: Temperature parameter of the softmax (the higher, the more uniform the distribution)

        Returns:
            Dict[str, float]: Dictionary of weights for each verb
        """
        # Concatenate all texts (target_verb + verb_dictionary)
        all_texts = [target_verb] + verb_dictionary

        # Encode all texts
        embeddings = self.encode_texts(all_texts)

        # Embedding of target_verb
        target_embedding = embeddings[0:1]  # (1, embedding_dim)

        # Embedding of verb_dictionary
        verb_embeddings = embeddings[1:]  # (len(verb_dictionary), embedding_dim)

        # Compute the cosine similarity
        # Dot product of target_embedding and each verb_embedding (cosine similarity since they are normalized)
        similarities = torch.mm(target_embedding, verb_embeddings.T).squeeze(
            0
        )  # (len(verb_dictionary),)

        # Scale with the temperature parameter
        scaled_similarities = similarities / temperature

        # softmax normalization
        weights = F.softmax(scaled_similarities, dim=0)

        # Return as a dictionary
        result = {}
        for i, verb in enumerate(verb_dictionary):
            result[verb] = weights[i].item()

        return result

    def calculate_similarities_batch(
        self,
        target_verbs: List[str],
        verb_dictionary: List[str],
        temperature: float = 1.0,
    ) -> List[Dict[str, float]]:
        """
        Compute the similarities for multiple Target Verbs at once

        Args:
            target_verbs: List of target verbs
            verb_dictionary: List of the verb dictionary
            temperature: Temperature parameter of the softmax

        Returns:
            List[Dict[str, float]]: List of weight dictionaries for each Target Verb
        """
        results = []
        for target_verb in target_verbs:
            weights = self.calculate_similarities(
                target_verb, verb_dictionary, temperature
            )
            results.append(weights)
        return results


def main():
    """Main function for CLIP similarity computation"""
    parser = argparse.ArgumentParser(description="CLIP similarity computation")
    parser.add_argument(
        "--target_verb",
        type=str,
        default="human action of high jump",
        help="Target Verb",
    )
    # parser.add_argument("--verb_dictionary", nargs="+",
    #                     default=["cartwheel", "dive", "handstand", "jump", "run",
    #                              "somersault", "stand", "throw", "turn", "walk"],
    #                     help="Verb Dictionary list")
    parser.add_argument(
        "--verb_dictionary",
        nargs="+",
        default=[
            "human action of cartwheeling",
            "human action of diving",
            "human action of handstanding",
            "human action of jumping",
            "human action of running",
            "human action of somersaulting",
            "human action of standing",
            "human action of throwing",
            "human action of turning",
            "human action of walking",
        ],
        help="Verb Dictionary list",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature parameter for softmax",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Calculation device (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--clip_backend",
        type=str,
        default="hf",
        choices=["hf", "openclip"],
        help="CLIP backend to use ('hf' or 'openclip')",
    )
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default=None,
        help=(
            "Name of the CLIP model. Use a HuggingFace Hub ID when backend='hf', "
            "or an OpenCLIP architecture name (e.g. ViT-B-32) when backend='openclip'. "
            "If unspecified, the default for each backend is used."
        ),
    )
    parser.add_argument(
        "--clip_pretrained",
        type=str,
        default=None,
        help="Pretrained tag of OpenCLIP (e.g. laion2b_s34b_b79k, openai)",
    )

    args = parser.parse_args()

    # Device setting
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Backend: {args.clip_backend}")
    print(f"CLIP model: {args.clip_model_name or '(default)'}")
    if args.clip_backend == "openclip":
        print(f"Pretrained: {args.clip_pretrained or '(default)'}")
    print(f"Target Verb: '{args.target_verb}'")
    print(f"Verb Dictionary: {args.verb_dictionary}")
    print(f"Temperature: {args.temperature}")

    try:
        clip = ClipSimilarityCalculator(
            device=device,
            model_name=args.clip_model_name,
            backend=args.clip_backend,
            pretrained=args.clip_pretrained,
        )

        # Compute the similarities
        weights = clip.calculate_similarities(
            args.target_verb, args.verb_dictionary, args.temperature
        )

        # Sort the weights in descending order
        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)

        print("result:")
        for verb, weight in sorted_weights:
            print(f"{verb:12s}: {weight:.4f}")

        print()
        print("sum:", sum(weights.values()))
        print("max:", max(weights.values()))
        print("min:", min(weights.values()))

    except FileNotFoundError as e:
        print(f"Error: CLIP model not found: {e}")
        print("Specify a correct model name with --clip_model_name")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
