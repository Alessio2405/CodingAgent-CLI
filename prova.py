"""
prova.py - Utility to calculate odd numbers.

Function:
- odd_numbers(n): Return a list of odd numbers from 1 to n (inclusive).
- say_ciao(): Print 'Ciao' to stdout.

Usage:
    python prova.py 10
"""

def odd_numbers(n: int) -> list[int]:
    """Return a list of odd numbers from 1 up to n (inclusive).

    Args:
        n (int): Upper bound.

    Returns:
        list[int]: Odd numbers in ascending order. Empty list if n < 1.

    Raises:
        TypeError: If n is not an integer.
    """
    if not isinstance(n, int):
        raise TypeError("n must be an integer")
    return list(range(1, n + 1, 2)) if n >= 1 else []


def say_ciao() -> None:
    """Print 'Ciao' to stdout."""
    print("Ciao")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python prova.py <n>")
        sys.exit(1)

    try:
        n_val = int(sys.argv[1])
    except ValueError:
        print("Please provide an integer value for n.")
        sys.exit(1)

    print(odd_numbers(n_val))