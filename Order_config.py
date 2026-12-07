
from copy import deepcopy

from Comibned_config import get_combined_conditions


# =========================================================
# Transformation-order comparison families
# =========================================================

ORDER_PAIRS = {

    "T1": "C1",

    "T2": "C2",

    "T3": "C3",

    "T4": "C4",

    "T5": "C7",

    "T6": "C8",

    "T7": "C9"
}


# =========================================================
# Generate reverse-order conditions
# =========================================================

def get_order_conditions():

    forward_conditions = get_combined_conditions()

    conditions = []

    for order_id, combination_id in (
        ORDER_PAIRS.items()
    ):

        matching_conditions = [

            condition

            for condition in forward_conditions

            if condition["combination_id"]
            == combination_id
        ]

        assert len(matching_conditions) == 3

        for forward in matching_conditions:

            forward_operations = deepcopy(
                forward["operations"]
            )

            assert len(forward_operations) == 2

            # Reverse the sequence without changing
            # any transformation parameters

            reverse_operations = deepcopy(
                forward_operations[::-1]
            )

            operation_names = [

                name

                for name, _ in reverse_operations
            ]

            condition_name = (

                f"{order_id.lower()}_"

                f"{'_'.join(operation_names)}_"

                f"{forward['severity']}"
            )

            conditions.append({

                "condition_name": condition_name,

                "order_id": order_id,

                "combination_id": combination_id,

                "severity": forward["severity"],

                "forward_condition":
                    forward["condition_name"],

                "forward_operations":
                    forward_operations,

                "operations":
                    reverse_operations,

                "forward_sequence":
                    forward["operation_sequence"],

                "operation_sequence":
                    " -> ".join(operation_names),

                "calculate_quality":
                    forward["calculate_quality"],

                "quality_metrics_reason":
                    forward["quality_metrics_reason"],

                "experimental_scope":
                    forward["experimental_scope"]
            })

    # Verify condition counts

    assert len(conditions) == 21

    assert len({

        condition["condition_name"]

        for condition in conditions

    }) == 21

    assert len({

        condition["forward_condition"]

        for condition in conditions

    }) == 21

    return conditions
