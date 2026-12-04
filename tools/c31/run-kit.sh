
#!/bin/sh
# Explicit bench runs use the caller-supplied empty, exclusive P2C aperture.
set -eu
kit=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "${1:-verify}" in
    verify)
        (cd "$kit"; sha256sum -c SHA256SUMS.txt)
        exec sh "$kit/loader/run.sh"
        ;;
    plan)
        exec sh "$kit/loader/run.sh" --plan
        ;;
    --freq-mhz)
        [ "$#" -ge 3 ] || { echo "required: --freq-mhz CLOCK --execute ..." >&2; exit 2; }
        hz="$2"; shift 2
        exec sh "$kit/loader/run.sh" --loader "$kit/loader/p2c_loader.aarch64" \
            --profile p2c --clock-mhz "$hz" "$@"
        ;;
    *)
        echo "usage: sh run.sh verify|plan|--freq-mhz CLOCK --execute ..." >&2
        exit 2
        ;;
esac
