import sys

def emit(key, count, sums):
    values = [count] + sums
    print(f"{key}\t" + ",".join(format(v, ".17g") for v in values))

def reducer():
    current_key = None
    current_count = 0
    current_sums = None
    n_features = None

    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t", 1)
        key, raw_values = parts
        values = raw_values.split(",")
        count = int(values[0])
        sums = [float(value) for value in values[1:]]
        if n_features is None:
            n_features = len(sums)
        if key != current_key:
            if current_key is not None:
                emit(current_key, current_count, current_sums)
            current_key = key
            current_count = 0
            current_sums = [0.0] * n_features
        current_count += count
        for i in range(n_features):
            current_sums[i] += sums[i]
    if current_key is not None:
        emit(current_key, current_count, current_sums)

if __name__ == "__main__":
    reducer()