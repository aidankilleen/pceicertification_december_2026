"""
PCEI Module 2 - Objective 2.4 (C)
Basic clustering / grouping of values in pure Python

One idea: group a list of numbers so that similar values end up together,
by repeatedly assigning each value to its nearest group centre and then
moving each centre to the average of its group (1-D k-means).

Example: group daily temperatures into 'cold', 'mild' and 'warm' days.

Run:  python 2_4c_grouping_values.py
Uses only the Python standard library.
"""

TEMPERATURES = [2, 4, 3, 11, 12, 5, 13, 21, 22, 10, 19, 1, 24, 14, 20]


def group_values(values, centres, rounds=10):
    for _ in range(rounds):
        groups = {c: [] for c in centres}
        for v in values:
            nearest = min(centres, key=lambda c: abs(v - c))   # 1-D distance
            groups[nearest].append(v)
        new_centres = [sum(g) / len(g) for g in groups.values() if g]
        if new_centres == centres:
            break
        centres = new_centres
    return groups


if __name__ == "__main__":
    print("Grouping values (1-D clustering) in pure Python")
    print("=" * 52)
    print("Values:", TEMPERATURES)
    groups = group_values(TEMPERATURES, centres=[0, 10, 20])
    names = ["cold", "mild", "warm"]
    for name, (centre, members) in zip(names, sorted(groups.items())):
        print(f"  {name:<5} (centre {centre:5.1f}): {sorted(members)}")
    print("\nThe group NAMES were added by a human - the algorithm only")
    print("found which values belong together.")
