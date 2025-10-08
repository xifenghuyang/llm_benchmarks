#/bin/bash


max() {
    local max_val=$1
    shift
    for num in "$@"; do
        if [ "$num" -gt "$max_val" ]; then
            max_val="$num"
        fi
    done
    echo "$max_val"
}
