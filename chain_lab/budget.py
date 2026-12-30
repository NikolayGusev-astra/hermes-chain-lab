def merge_budget(group_tokens: int, available: int) -> int:
    """Target 25-50% of the group, even when overhead exhausts the window."""
    minimum = max(2, (group_tokens + 3) // 4)
    return max(minimum, min(available, group_tokens // 2))


def merge_instruction(budget: int) -> str:
    return (
        f'Aim for about {budget} tokens. Prioritize exact IDs, paths, constraints, '
        'and replacements. Show what replaced what and which value is current. '
        'State each fact once. Omit filler before dropping details.'
    )
