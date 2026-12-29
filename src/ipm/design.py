"""Fixed model order, target contrasts, layer indices and doses."""

TARGET = {f"T{i}": ("Neuroticism" if i in (2, 5) else "Conscientiousness") for i in range(1, 6)}
MODELS = ("qwen35_4b", "qwen35_08b", "qwen35_2b_base", "olmo2_1b_instruct")


GRID = dict(
    zip(
        MODELS,
        [
            (8, 12, 17, 22, 26, 30),
            (6, 9, 13, 16, 20, 22),
            (6, 9, 13, 16, 20, 22),
            (4, 6, 8, 10, 13, 14),
        ],
    )
)
EXTRA = (11, 13, 16, 18, 21, 23)
DOSES = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
FIRST = ["O5", "C2", "E2", "A1", "N1"]
GROUP = {"T1": "A1", "T2": "A4", "T3": "A2", "T4": "A3", "T5": "A5"}
