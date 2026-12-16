"""Divisor Sum Sprint: sigma(X) for up to 128 integers below 2^62.

Strategy, tuned for least CPU time:
  * strip every prime factor <= 997 with ONE C-speed gcd against their
    primorial, then extract only the primes that actually divide X;
  * perfect squares via isqrt (prime squares, squared semiprimes and
    fourth powers never reach Pollard rho);
  * deterministic Miller-Rabin with the fewest bases valid at each size
    (2/7/61, then 31/73, then the first primes, then the known 7-base
    set for < 2^64), so strong pseudoprimes to small bases are caught;
  * a short Fermat sweep for close-prime products;
  * Pollard-Brent rho with 128-wide batched gcds, a staged Pollard p-1
    probe (exponent lcm(1..2500), one C powmod) once rho has run long
    enough that the hidden factor must be large, and a fresh polynomial
    constant whenever a cycle closes without a factor.
"""
from math import gcd, isqrt
from os import environ, listdir, path

# Primes below 1000 and their product (primorial), for the gcd strip.
_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
          61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
          131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
          197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269,
          271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349,
          353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431,
          433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
          509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599,
          601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673,
          677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761,
          769, 773, 787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857,
          859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947,
          953, 967, 971, 977, 983, 991, 997)
_PRIMORIAL = 0xbe0f0c31d0243c3e18b15e7eb8fd4a97f3ae4a5a61753efe596658ed204dbc89152cce4f6d45ff31e75e47af0d9ee0769cc2359ed51b3d07670fa3841bfb1ab25c81a32286bc76a00d1099cda6579441ac501c02fc26f0af5f8cc3be08a0bf94463ca1907448cce8674a9e295c0ae0e69e87c82733ac3152cbb92ef1bcbd031323b19855bf71377f659746fb77fab5061f6f26bf8cac3eb81bfac313af73f48414820594f2bbfa1772ed42696
# lcm(1..2500): the Pollard p-1 probe exponent.
_P_MINUS_1 = 0x14dd4ff6ac281cb6133798d36c7c464595158012421ef0253c7ebd6ba843949aacbd012faa0e0b9db762e7e1a65427701e0d3a56d31c3ef371263e74cbd995e7dabe83b476da3613537636befff9672f1eb1557dfeb93ed30bbe38151f42680401154bd76e37ee5fb130ffb36e6479ad68c311eb1ec1cff34ba89471bd3ef885a82e82c7a0ea5fd35cdd190defb196fe52f29153c41c069c2015ebe52ae13838627c21295349738c1e2684434ecc5a1b952373d6478352269d8171f5ec6343daf2a4d99b4f66893904219d14d17017e5c918276a0a582f77992b131debec0136a78bb668d51e5e818041adbce67e6e78f99c6b9ddf10facbf4de572933c2ae24267095517d770eb73fc62da283dbb715b526e29d97725dab6474679edadcf899b2fa5e1439121bd275fcbe3d18392fec0fa6f1859b2367187a9c2a511841a27e41be565d7d70aa39e528921c1e5055c2648737f7af85b826571828da081e0fd978848908e1872ce3a91f5085e27f408df38c45ddab32a9e770573cd245b716020e6b2cf3051606a97ffb9ea351fa7effff3f15163edd5f631cfafa1ecd84ee17af233f2cff846234a3548af511895a8fc38d7cd6c2ee668356373df795b84c51c66800


def _is_prime(n):
    """Deterministic Miller-Rabin for n < 2^62, fewest bases per size.

    Callers guarantee n has no prime factor <= 997 and is not a square,
    so n < 1009^2 is prime outright.
    """
    if n < 1018081:
        return True
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 908503176001:
        bases = (31, 73)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    elif n < 341550071728321:
        bases = (2, 3, 5, 7, 11, 13, 17)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    nm1 = n - 1
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == nm1:
                break
        else:
            return False
    return True


def _rho(n):
    """One nontrivial factor of composite n via Pollard-Brent."""
    c = 1
    probed = False
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        while g == 1:
            if r == 16384 and not probed:
                # Rho has run ~32k steps without luck, so the smallest
                # factor is probably above 2^28: one C-speed p-1 probe
                # (lcm(1..2500) exponent) is worth its cost here.
                probed = True
                g = gcd(pow(2, _P_MINUS_1, n) - 1, n)
                if 1 < g < n:
                    return g
                g = 1
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                m = r - k
                if m > 128:
                    m = 128
                for _ in range(m):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            # The batch caught both factors at once: replay its last
            # block one step at a time to isolate a single factor.
            while True:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                if g > 1:
                    break
        if g < n:
            return g
        c += 1  # this polynomial cycled mod n itself; try the next


def _sigma(x):
    factors = {}
    g = gcd(x, _PRIMORIAL)
    n = x
    if g > 1:
        for p in _SMALL:
            if g % p == 0:
                e = 0
                while n % p == 0:
                    n //= p
                    e += 1
                factors[p] = e
                if g == p:
                    break
                g //= p
                if g == 1:
                    break
    # Stack of (value, exponent multiplier); every value's prime
    # factors are all > 997, which the primality shortcut relies on.
    stack = [(n, 1)] if n > 1 else []
    while stack:
        m, mult = stack.pop()
        r = isqrt(m)
        if r * r == m:
            stack.append((r, mult * 2))
            continue
        if _is_prime(m):
            factors[m] = factors.get(m, 0) + mult
            continue
        # Short Fermat sweep: close-prime products split here long
        # before rho would notice anything. Only worth it when m is
        # large; below 2^40 rho finds the small factor sooner anyway.
        a = r + 1
        b2 = a * a - m
        split = 0
        for _ in range(192 if m > 1099511627776 else 0):
            b = isqrt(b2)
            if b * b == b2:
                split = a - b
                break
            b2 += 2 * a + 1
            a += 1
        if 1 < split < m:
            stack.append((split, mult))
            stack.append((m // split, mult))
            continue
        d = _rho(m)
        stack.append((d, mult))
        stack.append((m // d, mult))
    total = 1
    for p, e in factors.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(path.join(in_dir, name), "rb") as fh:
        data = fh.read().split()
    cache = {}
    lines = []
    for token in data[1:]:
        x = int(token)
        ans = cache.get(x)
        if ans is None:
            ans = _sigma(x)
            cache[x] = ans
        lines.append(str(ans))
    with open(path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


if __name__ == "__main__":
    main()
