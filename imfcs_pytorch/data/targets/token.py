"""A collection of handlers to parse and combine different targets, i.e. via "(CPS * NO_OF_PARTICLES)"."""

import re
import operator
import numpy as np

# Typing-specific imports
from typing import List, Tuple

# List of valid math operators.
MATH_OPERATOR_STR_TO_OP = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def validate_target_string(target_string: str):
    if "(" not in target_string and ")" not in target_string:
        # Case 1: When there are no brackets in the target name.
        # Based on the defined format of (PARAM_1 MATH_OP PARAM_2), reject anything invalid.
        # Invalid case 1: Any string that has more than 1 word, i.e. unspecified combinations.
        if len(re.findall(r"\w+", target_string)) != 1:
            raise ValueError(
                f"Combined targets must be defined in the format of '(PARAM_1 MATH_OP PARAM_2)', whereas individual targets must be defined as single word-strings 'PARAM'. Got an invalid multi-word string {target_string}."
            )
        # Invalid case 2: A string that has any invalid symbols.
        symbols = re.findall(r"[^\w\s\(\)]", target_string)
        if len(symbols) != 0:
            raise ValueError(
                f"Invalid symbols {symbols} found in string. To combine parameters with mathematical operations, the target string must be enclosed in brackets (). Got {target_string}."
            )
    else:
        # If any brackets are present, check to ensure that there it obeys the format.
        if not target_string[0] == "(" and target_string[-1] == ")":
            raise ValueError(
                f"To combine targets, the string must start and end with brackets in the format of '(PARAM_1 MATH_OP PARAM_2)'. Got {target_string}."
            )

        # Ensure that only valid mathematical operators are included.
        # Here, we deliberately truncate the string to exclude the first and last character
        # This ensures that we can catch any stray brackets as invalid symbols as well.
        symbols = re.findall(r"[^\w\s\(\)]", target_string[1:-1])
        for symbol in symbols:
            if symbol not in MATH_OPERATOR_STR_TO_OP.keys():
                raise ValueError(
                    f"Combination targets only support the following mathematical operators: {MATH_OPERATOR_STR_TO_OP.keys()}. Found {symbol} in target string {target_string}."
                )

        # Check to see if there is only 1 token.
        # If so, prompt the user to follow the standard format with no brackets.
        tokens = re.findall(r"\w+", target_string)
        if len(tokens) == 1:
            raise ValueError(
                f"Bracket format for combined targets was used, but only 1 target ({tokens[0]}) was specfied in {target_string}. To assign simple targets, do not use brackets."
            )
        if len(tokens) == 0:
            raise ValueError(
                f"Bracket format is used, but no targets were defined in {target_string}. This likely means an empty string was used."
            )

        # Ensure that the number of operator symbols is exactly one less than the number of target tokens.
        if len(symbols) != len(tokens) - 1:
            raise ValueError(
                f"Expected {len(tokens)} tokens to have {len(tokens) - 1} operators. Got {symbols} {len(symbols)} for {target_string}."
            )


def parse_target_tokens(target_string: str) -> List[str]:
    # Here, we presume that the validation has already been done.
    if "(" not in target_string and ")" not in target_string:
        # Case 1: When there are no brackets in the target name.
        return [target_string]
    else:
        # Since we only want to extract the target tokens
        # we do not need to enforce balanced brackets
        return re.findall(r"\w+", target_string)


def parse_target_tokens_and_ops(target_string: str) -> Tuple[List[str], List[callable]]:
    # Here, we presume that the validation has already been done.
    if "(" not in target_string and ")" not in target_string:
        # Case 1: When there are no brackets in the target name.
        # Here, there is only 1 target, so no operator.
        return [target_string], []
    else:
        # Case 2: When there are brackets.
        # Assuming validation steps are already done.
        # Format should be obeyed.
        return re.findall(r"\w+", target_string), [
            MATH_OPERATOR_STR_TO_OP[op_str]
            for op_str in re.findall(r"[^\w\s\(\)]", target_string)
        ]


def create_combined_targets(
    target_token_ind_lists: List[List[int]],
    target_token_ops: List[List[callable]],
    sampled_parameters: np.ndarray,
) -> np.ndarray:
    simulation_count, parameter_count = sampled_parameters.shape

    # Create the target array based on the number of target_tokens
    target_arr = np.empty((simulation_count, len(target_token_ind_lists)))

    # For each target, do the combinations.
    for target_ind, target_token_ind_list in enumerate(target_token_ind_lists):
        # From the validation steps, we know that there will always be at least one target.
        # Hence, initialize the targets with the first token.
        target_arr[:, target_ind] = sampled_parameters[:, target_token_ind_list[0]]

        # Then, apply the transformations if there are any ops.
        # The number of ops is validated to be 1-less than the number of tokens.
        # This loop will also be skipped if there is only 1 token.
        for target_token_ind, target_token_op in zip(
            target_token_ind_list[1:], target_token_ops[target_ind]
        ):
            target_arr[:, target_ind] = target_token_op(
                target_arr[:, target_ind], sampled_parameters[:, target_token_ind]
            )

    return target_arr


if __name__ == "__main__":

    def validate_and_get_token_count(target_string: str) -> int:
        validate_target_string(target_string)
        target_tokens = parse_target_tokens(target_string)

        print(f"INPUT: {target_string}.")
        print(f"TOKENS: {target_tokens} - {len(target_tokens)} tokens")
        print("-" * 12)

        return len(target_tokens)

    # Testing pass cases
    TARGET_STRING_PASS_CASES_STRING_TO_LENGTH = {
        "PARAM": 1,
        "(X + Y)": 2,
        "( X * Y )": 2,  # Testing extraneous whitesapce
        "(X + Y + Z)": 3,  # Testing 3 values.
        "(     A       +                B)": 2,  # More bad formatting whitespace.
        "(A_B_C + D_E_F/G_H_I)": 3,
    }

    for (
        target_string,
        expected_length,
    ) in TARGET_STRING_PASS_CASES_STRING_TO_LENGTH.items():
        token_count = validate_and_get_token_count(target_string)
        assert (
            token_count == expected_length
        ), f"Invalid token count {token_count} for {target_string}. Expected {expected_length}."

    TARGET_STRING_FAIL_CASE = [
        "",
        " ",
        "(PARAM_1",
        "()",
        "(A & B)",
        "(A *+ B)",
        "(basdjfhalks)",
        "!#$^(",
    ]

    for fail_case_string in TARGET_STRING_FAIL_CASE:
        print(f"Testing '{fail_case_string}'")
        try:
            validate_target_string(fail_case_string)
        except ValueError as e:
            print(e)
            print("Expected error")
        else:
            validate_target_string(fail_case_string)
        print("-" * 12)
