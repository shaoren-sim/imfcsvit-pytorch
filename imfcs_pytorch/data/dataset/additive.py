import re
import torch
import numpy as np
from ast import literal_eval
from torch.utils.data import Dataset

from imfcs_pytorch.data.simulation.utils.queue import SimulationQueue
from imfcs_pytorch.data.targets.token import MATH_OPERATOR_STR_TO_OP

# Typing-specific imports
from typing import Dict, List, Tuple, Union
from torchvision.transforms import v2 as T


def string_is_number(s: str) -> bool:
    """From: https://stackoverflow.com/questions/354038/how-do-i-check-if-a-string-represents-a-number-float-or-int"""
    try:
        float(s)
        return True
    except ValueError:
        return False


# Simple parser that also builds the target collation function from queries.
class CollationQueryParser:
    def __init__(self, existing_target_names: List[str]):
        self.existing_target_names = existing_target_names

    @staticmethod
    def parse_tokens(query_string: str) -> List[str]:
        # Parse tokens in a way that includes decimal numbers in the form 9.1
        return re.findall(r"\d+\.\d+|\w+", query_string)

    @staticmethod
    def parse_symbols(query_string: str) -> List[str]:
        # Parse symbols while still allowing decimal numbers to be considered valid tokens.
        symbols = re.findall(r"(?<!\d)[^\w\s\(\)\d](?!\d)", query_string)
        return symbols

    def validate_query(self, query: Dict[str, str]):
        for query_value in query.values():
            if not isinstance(query_value, str):
                raise ValueError(
                    f"Error when parsing query {query_value}. Queries must be of type str, got type of {type(query_value)}"
                )
            # Start by validating the tokens, i.e. the class names.
            tokens = self.parse_tokens(query_value)
            for token in tokens:
                # Step 1: Validate that each token has a valid identifier
                # This indicates the collation ordering, and must be included to prevent ambiguity.
                if "_current" not in token and "_next" not in token:
                    # Alt-case to ensure that digits are allowed.
                    # This case is to allow for "hard switches", like classification for 1- vs 2-particle cases.
                    if string_is_number(token):
                        continue
                    raise ValueError(
                        f"Query does not contain '_current' or '_next' prefix to indicate collation ordering in token '{token}'."
                    )
                # Step 2: Validate that tokens are valid existing target names.
                # This ensures that we are actually accessing values that can be collated.
                token_stripped = token.removesuffix("_current").removesuffix("_next")
                if token_stripped not in self.existing_target_names:
                    raise ValueError(
                        f"Token {token_stripped} is not part of the existing targets: {self.existing_target_names}"
                    )

            # Validate symbols.
            symbols = self.parse_symbols(query_value)
            for symbol in symbols:
                if symbol not in MATH_OPERATOR_STR_TO_OP.keys():
                    raise ValueError(
                        f"Combination targets only support the following mathematical operators: {MATH_OPERATOR_STR_TO_OP.keys()}. Found {symbol} in target string {query_value}."
                    )

    @staticmethod
    def extract_values_from_stack(
        stacked_current_next_batch: np.ndarray, index: Union[int, float], order: int
    ) -> np.ndarray:
        if order != -1:
            # Standard case where we extract from the stacked current/next batch.
            # This happens when the query contains a "_current" or "_next" suffix.
            return stacked_current_next_batch[[index], order]
        else:
            # Alternative case where order = -1
            # This case is triggered when the query contains a numeric value.
            # Following the semantics, the 'index' here will be a literal eval of the token.
            return index

    def generate_target_collation_function(self, query: Dict[str, str]) -> callable:
        # For the purposes of currying effectively, we parse out the indices of the targets.
        # This allows us to run the collation process in a more effective manner.
        # It is also likely better than doing the casts to dicts in terms of efficiency.
        collation_mapping = {}
        for ind, (_, query_string) in enumerate(query.items()):
            # Parse out the tokens and the symbols.
            tokens = self.parse_tokens(query_string)
            symbols = self.parse_symbols(query_string)

            # Verify that these lists are of the right lengths.
            if len(symbols) != len(tokens) - 1:
                raise ValueError(
                    f"Parsing of tokens and symbols produced an incorrect set of combinations for {query_string}. Expected {tokens} to have a length that is 1 more than {symbols}"
                )

            # parse out the indices of each target token.
            # For "simplicity", we also store the ordering via the '_current' or '_next' suffixes.
            index_order_pair = []
            for token in tokens:
                # Find the order (Whether it is from the current target, or the next)
                if "_current" in token:
                    order = 0
                    index_order_pair.append(
                        (
                            self.existing_target_names.index(
                                token.removesuffix("_current").removesuffix("_next")
                            ),
                            order,
                        )
                    )
                elif "_next" in token:
                    order = 1
                    index_order_pair.append(
                        (
                            self.existing_target_names.index(
                                token.removesuffix("_current").removesuffix("_next")
                            ),
                            order,
                        )
                    )
                else:
                    # Here, assign a case with order = -1 there is no mark.
                    # Based on the validation steps, this can be assumed to be a number.
                    if not string_is_number(token):
                        raise ValueError(
                            f"Token {token} cannot be properly parsed. The only valid tokens in the query string are `TARGET_NAME_current`, `TARGET_NAME_next`, or valid numbers."
                        )
                    order = -1

                    index_order_pair.append(
                        (
                            literal_eval(token),
                            order,
                        )
                    )
            # parse out the mathematical operations required.
            ops = []
            for symbol in symbols:
                ops.append(MATH_OPERATOR_STR_TO_OP[symbol])

            collation_mapping[ind] = {
                "index_order_pair": index_order_pair,
                "ops": ops,
            }

        # Creating the collation function in-place
        def _collation_fn(
            current_target_batch: np.ndarray, next_target_batch: np.ndarray
        ) -> np.ndarray:
            new_batch = np.zeros((len(collation_mapping)))

            # Stack the batches to allow for more optimized accessing via vectorization.
            current_next_batch = np.stack(
                [current_target_batch, next_target_batch], axis=-1
            )

            for i, mapping in collation_mapping.items():
                # Unpack the mapping into the indices and the ops
                index_order_pair = mapping["index_order_pair"]
                ops = mapping["ops"]

                # We know that there will always be at least 1 target (i.e. a no-operation target)
                # initialize accordingly
                index, order = index_order_pair[0]
                new_batch[[i]] = self.extract_values_from_stack(
                    current_next_batch, index, order
                )

                for (index, order), op in zip(index_order_pair[1:], ops):
                    new_batch[[i]] = op(
                        new_batch[[i]],
                        self.extract_values_from_stack(
                            current_next_batch, index, order
                        ),
                    )

            return new_batch

        return _collation_fn


def default_sample_collation(current: np.ndarray, next: np.ndarray) -> np.ndarray:
    """Default implementation for sample collation.

    This handles the easiest case by adding two samples together.
    """
    return current + next


def target_arrays_to_dict(target_arr: np.ndarray, target_name_list: List[str]):
    # Target batches exist in the shape [batch_size, classes]
    # Thus, we can use a simple dictionary comprehension to do the casting.
    return {target_name_list[i]: target_arr[:, i] for i in range(len(target_name_list))}


class AdditiveDataset(Dataset):
    def __init__(
        self,
        total_sequences: int,
        simulation_queue: SimulationQueue,
        transforms: torch.nn.Module,
        target_name_list: List[str],
        target_collate_function: callable,
        sample_collate_function: callable = default_sample_collation,
        num_collations: int = 2,
        **kwargs,
    ):
        """Modified wrapper class that can collate samples together.

        When the targets need to be changed (for example, if the targets are NO_OF_PARTICLES), the `target_collate_function` argument can be used to perform addition.
        """
        self.total_sequences = total_sequences
        self.simulation_queue = simulation_queue
        self.transforms = transforms

        # Keep memory of the target names.
        # This is needed as collation relies on the association of targets as key/value pairs.
        self.target_name_list = target_name_list

        # Functions to handle target collation.
        self.sample_collate_function = sample_collate_function
        self.target_collate_function = target_collate_function
        self.num_collations = num_collations

    def __len__(self):
        return self.total_sequences

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        # Simulation queue might be blocked. Keep a retry loop.
        while True:
            try:
                batch = (
                    self.simulation_queue.get_result_from_queue()
                )  # Get batch from queue
                # Unpack batch into inputs and targets.
                samples, targets = batch

                # Here, inherently skip the collation steps if num_collations is 1.
                for collation_step in range(1, self.num_collations):
                    batch = (
                        self.simulation_queue.get_result_from_queue()
                    )  # Get batch from queue
                    # Unpack batch into samples and targets.
                    _samples, _targets = batch

                    # For future steps, do collation.
                    samples = self.sample_collate_function(samples, _samples)
                    targets = self.target_collate_function(targets, _targets)

                # Apply transformations to input if needed.
                if self.transforms:
                    samples = self.transforms(samples)

                return (
                    samples,
                    targets,
                )  # Yield the batch in the form of a tuple (input, target)
            except IndexError:
                print("Queue empty, waiting for retry.")


def create_additive_dataset(
    total_sequences: int, simulation_queue: SimulationQueue, transforms: T = None
) -> Dataset:
    return AdditiveDataset(total_sequences, simulation_queue, transforms)


if __name__ == "__main__":
    print("Testing simple collation cases")
    target_name_list = ["ABC", "DEF", "GHI"]
    current_batch = np.arange(3)

    assert len(target_name_list) == current_batch.shape[-1]

    # Create the initial batch while also testing the function that casts arrays to dicts.

    # Make a dummy 2nd batch.
    next_batch = np.random.randint(1, 100, size=3)

    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query({"ABC": "ABC_current + ABC_next"})
    query_parser.validate_query({"ABC": "ABC_current"})
    query_parser.validate_query({"ABC": "ABC_current + 2"})

    try:
        query_parser.validate_query({"daksjdh": "dhkasdjhkk + asjdaksdh"})
    except ValueError as e:
        print(e)
        print("Expected fail case.")

    try:
        query_parser.validate_query({"ZZZ": "ZZZ_current + ZZZ_next"})
    except ValueError as e:
        print(e)
        print("Expected fail case.")

    # Testing a few simple cases
    # Case 1: Add 'ABC' from 1 to 'ABC' from 2
    query = {"ABC": "ABC_current + ABC_next"}
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = current_batch[[0]] + next_batch[[0]]

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"

    # Case 2: Changing the targets all to 2.
    # This emulates the classification task, where 2-inputs are added to form a 2-particle sample.
    query = {"ABC": "2"}
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = np.full_like(current_batch[[0]], fill_value=2)

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"

    # Case 2b: Changing the targets all to 2.0.
    # Same as above, but the challenge here is the decimal point '.'
    # This aims to solve the problem of symbol parsing with '.'s
    query = {"ABC": "2.0"}
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = np.full_like(current_batch[[0]], fill_value=2, dtype=float)

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"
    # Case 3: Merge of cases 1 and 2.
    # This emulates the classification task, where 2-inputs are added to form a 2-particle sample.
    query = {"ABC": "ABC_current + ABC_next + 2"}
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = current_batch[[0]] + next_batch[[0]] + 2

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"

    # Case 4: Testing multiple targets.
    # This emulates the classification task, where 2-inputs are added to form a 2-particle sample.
    query = {
        "ABC_new": "ABC_current + ABC_next",
        "DEF_new": "3.4",
        "GHI_new": "DEF_current - ABC_next + GHI_next + 2.0",
    }
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = np.concatenate(
        [
            current_batch[[0]] + next_batch[[0]],
            np.full_like(current_batch[[0]], 3.4, dtype=float),
            current_batch[[1]] - next_batch[[0]] + next_batch[[2]] + 2.0,
        ],
        axis=0,
    )

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"

    # Case 5: Testing the generation of an "F1" target.
    # This was introduced to test the limitations of this query language.
    # The problem with generating the fraction of the current is that it generally requires a bracket operation.
    # Also, the initial implementation of the parser also only handled left-to-right operations without memory.
    # For now, the workaround will be to have 2 values corresponding to the individual NO_OF_PARTICLES.
    # This is in contrast to the proportion idea
    # TODO: Consider creating a new parser entirely.
    query = {"ABC_1": "ABC_current", "ABC_2": "ABC_next"}
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = np.concatenate(
        [current_batch[[0]], next_batch[[0]]],
        axis=0,
    )

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)

    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"

    # Case 5b: Testing the generation of an "F1" target.
    query = {
        "ABC_1": "ABC_current",
        "ABC_2": "ABC_next",
        "ABC_1+ABC_2": "ABC_current + ABC_next",
    }
    # Testing the query parser
    query_parser = CollationQueryParser(existing_target_names=target_name_list)
    query_parser.validate_query(query)
    # Pre-compute the GT to ensure that our definitions are correct.
    gt = np.concatenate(
        [
            current_batch[[0]],
            next_batch[[0]],
            current_batch[[0]] + next_batch[[0]],
        ],
        axis=0,
    )

    collation_function = query_parser.generate_target_collation_function(query)
    collated_values = collation_function(current_batch, next_batch)
    assert (
        collated_values.shape == gt.shape
    ), f"Shape mismatch between collated values {collated_values.shape} and gt {gt.shape}"
    assert np.all(
        collated_values == gt
    ), f"Collation does not match ground truth for query {query}"
