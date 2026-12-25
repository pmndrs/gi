set -eu
cd "$(dirname "$0")"
cxx=${CXX:-clang++}
"$cxx" -std=c++17 -O3 -pthread paths.cpp -o paths
"$cxx" -std=c++17 -O3 -pthread motion.cpp -o motion
for lamp in A B; do
    input=boxes.txt
    name=paths
    if [ "$lamp" = B ]; then input=lamp-b.txt; name=lamp-b; fi
    for seed in 281 919; do
        ./paths 256 "$seed" "$name-$seed.bin" < "$input"
        for dx in 0.6 1.2; do
            ./motion 256 "$seed" "$lamp-$dx-$seed.bin" "$dx" < "$input"
        done
    done
done
python3 -B references.py
