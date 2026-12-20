/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-DIV, zero-FPU ISO C99 multi-limb signed big-integer,
 * SplitRank reciprocal prime-sieve, integer square-root, 4D lattice bounding
 * parallelogram, 62-step batched Bernstein-Yang GCD/XGCD/InvMod/Kronecker,
 * Hensel power-of-two inversion, masked crossing-latch Cornacchia two-square
 * solver, and Theorem 2.1 oversized-prime quaternion ideal rerandomizer.
 */

#include "safe_sqisign.h"
#include <string.h>

/* =========================================================================
 * Public Constants and Precomputed Tables
 * ========================================================================= */

const safe_sqisign_ibz_t safe_sqisign_ibz_const_zero = { 1, { UINT64_C(0) } };
const safe_sqisign_ibz_t safe_sqisign_ibz_const_one  = { 2, { UINT64_C(1) } };
const safe_sqisign_ibz_t safe_sqisign_ibz_const_two  = { 3, { UINT64_C(2) } };
const safe_sqisign_ibz_t safe_sqisign_ibz_const_three = { 3, { UINT64_C(3) } };

/* SQIsign Round-3 Level-1 ramified prime p = 3 * 2^324 - 1 (bitlen = 327). */
const safe_sqisign_quat_alg_t safe_sqisign_pinfty_p324_3 = {
    {
        327,
        {
            UINT64_C(0xffffffffffffffff),
            UINT64_C(0xffffffffffffffff),
            UINT64_C(0xffffffffffffffff),
            UINT64_C(0xffffffffffffffff),
            UINT64_C(0xffffffffffffffff),
            UINT64_C(0x000000000000002f)
        }
    }
};

/*
 * Precomputed SplitRank floor-reciprocal entries for all 171 small odd primes
 * in [3, 1021] matching upstream qlapoty_aggressive_primes[171]. Entries 0..32
 * also match the odd primes of qlapoty_jacobi_bases[34] = {2, 3, ..., 139}.
 */
static const safe_sqisign_prime_recip_t safe_sqisign_sieve_primes[171] = {
    {    3U,  1U, UINT32_C(0xaaaaaaaa), UINT64_C(0xaaaaaaaaaaaaaaaa) },
    {    5U,  2U, UINT32_C(0xcccccccc), UINT64_C(0xcccccccccccccccc) },
    {    7U,  2U, UINT32_C(0x92492492), UINT64_C(0x9249249249249249) },
    {   11U,  3U, UINT32_C(0xba2e8ba2), UINT64_C(0xba2e8ba2e8ba2e8b) },
    {   13U,  3U, UINT32_C(0x9d89d89d), UINT64_C(0x9d89d89d89d89d89) },
    {   17U,  4U, UINT32_C(0xf0f0f0f0), UINT64_C(0xf0f0f0f0f0f0f0f0) },
    {   19U,  4U, UINT32_C(0xd79435e5), UINT64_C(0xd79435e50d79435e) },
    {   23U,  4U, UINT32_C(0xb21642c8), UINT64_C(0xb21642c8590b2164) },
    {   29U,  4U, UINT32_C(0x8d3dcb08), UINT64_C(0x8d3dcb08d3dcb08d) },
    {   31U,  4U, UINT32_C(0x84210842), UINT64_C(0x8421084210842108) },
    {   37U,  5U, UINT32_C(0xdd67c8a6), UINT64_C(0xdd67c8a60dd67c8a) },
    {   41U,  5U, UINT32_C(0xc7ce0c7c), UINT64_C(0xc7ce0c7ce0c7ce0c) },
    {   43U,  5U, UINT32_C(0xbe82fa0b), UINT64_C(0xbe82fa0be82fa0be) },
    {   47U,  5U, UINT32_C(0xae4c415c), UINT64_C(0xae4c415c9882b931) },
    {   53U,  5U, UINT32_C(0x9a90e7d9), UINT64_C(0x9a90e7d95bc609a9) },
    {   59U,  5U, UINT32_C(0x8ad8f2fb), UINT64_C(0x8ad8f2fba9386822) },
    {   61U,  5U, UINT32_C(0x864b8a7d), UINT64_C(0x864b8a7de6d1d608) },
    {   67U,  6U, UINT32_C(0xf4898d5f), UINT64_C(0xf4898d5f85bb3950) },
    {   71U,  6U, UINT32_C(0xe6c2b448), UINT64_C(0xe6c2b4481cd85689) },
    {   73U,  6U, UINT32_C(0xe070381c), UINT64_C(0xe070381c0e070381) },
    {   79U,  6U, UINT32_C(0xcf6474a8), UINT64_C(0xcf6474a8819ec8e9) },
    {   83U,  6U, UINT32_C(0xc565c87b), UINT64_C(0xc565c87b5f9d4d1b) },
    {   89U,  6U, UINT32_C(0xb81702e0), UINT64_C(0xb81702e05c0b8170) },
    {   97U,  6U, UINT32_C(0xa8e83f57), UINT64_C(0xa8e83f5717c0a8e8) },
    {  101U,  6U, UINT32_C(0xa237c32b), UINT64_C(0xa237c32b16cfd772) },
    {  103U,  6U, UINT32_C(0x9f1165e7), UINT64_C(0x9f1165e7254813e2) },
    {  107U,  6U, UINT32_C(0x991f1a51), UINT64_C(0x991f1a515885fb37) },
    {  109U,  6U, UINT32_C(0x964fda6c), UINT64_C(0x964fda6c0964fda6) },
    {  113U,  6U, UINT32_C(0x90fdbc09), UINT64_C(0x90fdbc090fdbc090) },
    {  127U,  6U, UINT32_C(0x81020408), UINT64_C(0x8102040810204081) },
    {  131U,  7U, UINT32_C(0xfa232cf2), UINT64_C(0xfa232cf252138abf) },
    {  137U,  7U, UINT32_C(0xef2eb71f), UINT64_C(0xef2eb71fc4345238) },
    {  139U,  7U, UINT32_C(0xebbdb2a5), UINT64_C(0xebbdb2a5c1619c8b) },
    {  149U,  7U, UINT32_C(0xdbeb61ee), UINT64_C(0xdbeb61eed19c5957) },
    {  151U,  7U, UINT32_C(0xd901b203), UINT64_C(0xd901b2036406c80d) },
    {  157U,  7U, UINT32_C(0xd0b69fcb), UINT64_C(0xd0b69fcbd2580d0b) },
    {  163U,  7U, UINT32_C(0xc907da4e), UINT64_C(0xc907da4e871146ac) },
    {  167U,  7U, UINT32_C(0xc4372f85), UINT64_C(0xc4372f855d824ca5) },
    {  173U,  7U, UINT32_C(0xbd691047), UINT64_C(0xbd69104707661aa2) },
    {  179U,  7U, UINT32_C(0xb70fbb5a), UINT64_C(0xb70fbb5a19be3658) },
    {  181U,  7U, UINT32_C(0xb509e68a), UINT64_C(0xb509e68a9b94821f) },
    {  191U,  7U, UINT32_C(0xab8f69e2), UINT64_C(0xab8f69e28359cd11) },
    {  193U,  7U, UINT32_C(0xa9c84a47), UINT64_C(0xa9c84a47a07f5637) },
    {  197U,  7U, UINT32_C(0xa655c439), UINT64_C(0xa655c4392d7b73a7) },
    {  199U,  7U, UINT32_C(0xa4a9cf1d), UINT64_C(0xa4a9cf1d96833751) },
    {  211U,  7U, UINT32_C(0x9b4c6f9e), UINT64_C(0x9b4c6f9ef03a3ca9) },
    {  223U,  7U, UINT32_C(0x92f11384), UINT64_C(0x92f113840497889c) },
    {  227U,  7U, UINT32_C(0x905a3863), UINT64_C(0x905a38633e06c43a) },
    {  229U,  7U, UINT32_C(0x8f1779d9), UINT64_C(0x8f1779d9fdc3a218) },
    {  233U,  7U, UINT32_C(0x8ca29c04), UINT64_C(0x8ca29c046514e023) },
    {  239U,  7U, UINT32_C(0x891ac73a), UINT64_C(0x891ac73ae9819b50) },
    {  241U,  7U, UINT32_C(0x87f78087), UINT64_C(0x87f78087f78087f7) },
    {  251U,  7U, UINT32_C(0x828cbfbe), UINT64_C(0x828cbfbeb9a020a3) },
    {  257U,  8U, UINT32_C(0xff00ff00), UINT64_C(0xff00ff00ff00ff00) },
    {  263U,  8U, UINT32_C(0xf92fb221), UINT64_C(0xf92fb2211855a865) },
    {  269U,  8U, UINT32_C(0xf3a0d52c), UINT64_C(0xf3a0d52cba872336) },
    {  271U,  8U, UINT32_C(0xf1d48bce), UINT64_C(0xf1d48bcee0d399fa) },
    {  277U,  8U, UINT32_C(0xec979118), UINT64_C(0xec979118f3fc4da1) },
    {  281U,  8U, UINT32_C(0xe939651f), UINT64_C(0xe939651fe2d8d35c) },
    {  283U,  8U, UINT32_C(0xe79372e2), UINT64_C(0xe79372e225fe30d9) },
    {  293U,  8U, UINT32_C(0xdfac1f74), UINT64_C(0xdfac1f74346c575f) },
    {  307U,  8U, UINT32_C(0xd578e97c), UINT64_C(0xd578e97c3f5fe550) },
    {  311U,  8U, UINT32_C(0xd2ba083b), UINT64_C(0xd2ba083b445250ab) },
    {  313U,  8U, UINT32_C(0xd161543e), UINT64_C(0xd161543e28e50274) },
    {  317U,  8U, UINT32_C(0xcebcf8bb), UINT64_C(0xcebcf8bb5b4169ca) },
    {  331U,  8U, UINT32_C(0xc5fe7403), UINT64_C(0xc5fe740317f9d00c) },
    {  337U,  8U, UINT32_C(0xc2780613), UINT64_C(0xc2780613c0309e01) },
    {  347U,  8U, UINT32_C(0xbcdd535d), UINT64_C(0xbcdd535db1cc5b7b) },
    {  349U,  8U, UINT32_C(0xbbc8408c), UINT64_C(0xbbc8408cd63069a0) },
    {  353U,  8U, UINT32_C(0xb9a7862a), UINT64_C(0xb9a7862a0ff46587) },
    {  359U,  8U, UINT32_C(0xb68d3134), UINT64_C(0xb68d31340e4307d8) },
    {  367U,  8U, UINT32_C(0xb2927c29), UINT64_C(0xb2927c29da5519cf) },
    {  373U,  8U, UINT32_C(0xafb321a1), UINT64_C(0xafb321a1496fdf0e) },
    {  379U,  8U, UINT32_C(0xaceb0f89), UINT64_C(0xaceb0f891e6551bb) },
    {  383U,  8U, UINT32_C(0xab1cbdd3), UINT64_C(0xab1cbdd3e2970f5f) },
    {  389U,  8U, UINT32_C(0xa8791708), UINT64_C(0xa87917088e262b6f) },
    {  397U,  8U, UINT32_C(0xa513fd6b), UINT64_C(0xa513fd6bb00a513f) },
    {  401U,  8U, UINT32_C(0xa36e71a2), UINT64_C(0xa36e71a2cb033128) },
    {  409U,  8U, UINT32_C(0xa03c1688), UINT64_C(0xa03c1688732b3032) },
    {  419U,  8U, UINT32_C(0x9c69169b), UINT64_C(0x9c69169b30446df9) },
    {  421U,  8U, UINT32_C(0x9baade8e), UINT64_C(0x9baade8e4a2f6e0f) },
    {  431U,  8U, UINT32_C(0x980e4156), UINT64_C(0x980e4156201301c8) },
    {  433U,  8U, UINT32_C(0x975a750f), UINT64_C(0x975a750ff68a58af) },
    {  439U,  8U, UINT32_C(0x9548e497), UINT64_C(0x9548e4979e0829fc) },
    {  443U,  8U, UINT32_C(0x93efd1c5), UINT64_C(0x93efd1c50e726b7c) },
    {  449U,  8U, UINT32_C(0x91f5bcb8), UINT64_C(0x91f5bcb8bb02d9cc) },
    {  457U,  8U, UINT32_C(0x8f67a1e3), UINT64_C(0x8f67a1e3fdc26178) },
    {  461U,  8U, UINT32_C(0x8e2917e0), UINT64_C(0x8e2917e0e702c6cd) },
    {  463U,  8U, UINT32_C(0x8d8be33f), UINT64_C(0x8d8be33f95d71590) },
    {  467U,  8U, UINT32_C(0x8c55841c), UINT64_C(0x8c55841c815ed5ca) },
    {  479U,  8U, UINT32_C(0x88d180cd), UINT64_C(0x88d180cd3a4133d7) },
    {  487U,  8U, UINT32_C(0x869222b1), UINT64_C(0x869222b1acf1ce96) },
    {  491U,  8U, UINT32_C(0x85797b91), UINT64_C(0x85797b917765ab89) },
    {  499U,  8U, UINT32_C(0x8355ace3), UINT64_C(0x8355ace3c897db0f) },
    {  503U,  8U, UINT32_C(0x824a4e60), UINT64_C(0x824a4e60b3262bc4) },
    {  509U,  8U, UINT32_C(0x80c121b2), UINT64_C(0x80c121b28bd1ba97) },
    {  521U,  9U, UINT32_C(0xfb93e672), UINT64_C(0xfb93e672fa98528c) },
    {  523U,  9U, UINT32_C(0xfa9d9d1f), UINT64_C(0xfa9d9d1fd102728a) },
    {  541U,  9U, UINT32_C(0xf246facb), UINT64_C(0xf246facb799ca0e3) },
    {  547U,  9U, UINT32_C(0xef9ea78b), UINT64_C(0xef9ea78bef26d838) },
    {  557U,  9U, UINT32_C(0xeb51599f), UINT64_C(0xeb51599f7ba23d96) },
    {  563U,  9U, UINT32_C(0xe8cf58aa), UINT64_C(0xe8cf58aaf8451d8e) },
    {  569U,  9U, UINT32_C(0xe65ae1db), UINT64_C(0xe65ae1db1b71d3e8) },
    {  571U,  9U, UINT32_C(0xe58c5449), UINT64_C(0xe58c544986f2ff8d) },
    {  577U,  9U, UINT32_C(0xe32942fe), UINT64_C(0xe32942feab421b81) },
    {  587U,  9U, UINT32_C(0xdf4a9368), UINT64_C(0xdf4a93683b4fcf27) },
    {  593U,  9U, UINT32_C(0xdd0833cd), UINT64_C(0xdd0833cdec244358) },
    {  599U,  9U, UINT32_C(0xdad16a6a), UINT64_C(0xdad16a6ad840f62b) },
    {  601U,  9U, UINT32_C(0xda17006d), UINT64_C(0xda17006d0b803685) },
    {  607U,  9U, UINT32_C(0xd7ef2151), UINT64_C(0xd7ef215165a40f2e) },
    {  613U,  9U, UINT32_C(0xd5d20fde), UINT64_C(0xd5d20fde972d8538) },
    {  617U,  9U, UINT32_C(0xd46f3234), UINT64_C(0xd46f3234475d5add) },
    {  619U,  9U, UINT32_C(0xd3bf7ba8), UINT64_C(0xd3bf7ba852b6cc4d) },
    {  631U,  9U, UINT32_C(0xcfb8988b), UINT64_C(0xcfb8988b90067dc4) },
    {  641U,  9U, UINT32_C(0xcc7b01ff), UINT64_C(0xcc7b01ff3384fe00) },
    {  643U,  9U, UINT32_C(0xcbd82fc6), UINT64_C(0xcbd82fc6ab32901f) },
    {  647U,  9U, UINT32_C(0xca95906b), UINT64_C(0xca95906b9f74b92c) },
    {  653U,  9U, UINT32_C(0xc8b90a95), UINT64_C(0xc8b90a95c20ee5bb) },
    {  659U,  9U, UINT32_C(0xc6e5321c), UINT64_C(0xc6e5321cbf203e27) },
    {  661U,  9U, UINT32_C(0xc64b2278), UINT64_C(0xc64b22780f7ddeb1) },
    {  673U,  9U, UINT32_C(0xc2c1ff3d), UINT64_C(0xc2c1ff3d3e00c2c1) },
    {  677U,  9U, UINT32_C(0xc19b6a41), UINT64_C(0xc19b6a41cbd11c5c) },
    {  683U,  9U, UINT32_C(0xbfe802ff), UINT64_C(0xbfe802ffa00bfe80) },
    {  691U,  9U, UINT32_C(0xbdaf3c63), UINT64_C(0xbdaf3c6349b99bf8) },
    {  701U,  9U, UINT32_C(0xbafa85a9), UINT64_C(0xbafa85a9158bde66) },
    {  709U,  9U, UINT32_C(0xb8de6b99), UINT64_C(0xb8de6b9974a050e1) },
    {  719U,  9U, UINT32_C(0xb64c31d8), UINT64_C(0xb64c31d8d5a14a6a) },
    {  727U,  9U, UINT32_C(0xb44aa6e9), UINT64_C(0xb44aa6e91c85cf67) },
    {  733U,  9U, UINT32_C(0xb2d0d9ee), UINT64_C(0xb2d0d9ee899ab7b4) },
    {  739U,  9U, UINT32_C(0xb15d2f75), UINT64_C(0xb15d2f756f32ec41) },
    {  743U,  9U, UINT32_C(0xb068be30), UINT64_C(0xb068be30ed0cbf91) },
    {  751U,  9U, UINT32_C(0xae87ab76), UINT64_C(0xae87ab7648f2b4aa) },
    {  757U,  9U, UINT32_C(0xad2589a3), UINT64_C(0xad2589a356e95796) },
    {  761U,  9U, UINT32_C(0xac3c8d49), UINT64_C(0xac3c8d49abe66f03) },
    {  769U,  9U, UINT32_C(0xaa71da0c), UINT64_C(0xaa71da0ca6732ef0) },
    {  773U,  9U, UINT32_C(0xa9900fe5), UINT64_C(0xa9900fe5817d8423) },
    {  787U,  9U, UINT32_C(0xa68bdf78), UINT64_C(0xa68bdf78ae5a6df2) },
    {  797U,  9U, UINT32_C(0xa474eb1f), UINT64_C(0xa474eb1f28268b67) },
    {  809U,  9U, UINT32_C(0xa2046e1f), UINT64_C(0xa2046e1f02d913ef) },
    {  811U,  9U, UINT32_C(0xa19e253f), UINT64_C(0xa19e253f72959f68) },
    {  821U,  9U, UINT32_C(0x9fa63283), UINT64_C(0x9fa6328395fba274) },
    {  823U,  9U, UINT32_C(0x9f42e095), UINT64_C(0x9f42e0954eb28bf9) },
    {  827U,  9U, UINT32_C(0x9e7dada8), UINT64_C(0x9e7dada8b4c75a14) },
    {  829U,  9U, UINT32_C(0x9e1bcae2), UINT64_C(0x9e1bcae2a9d7daf1) },
    {  839U,  9U, UINT32_C(0x9c395d10), UINT64_C(0x9c395d102bf0222c) },
    {  853U,  9U, UINT32_C(0x99a8f74b), UINT64_C(0x99a8f74bedfe3305) },
    {  857U,  9U, UINT32_C(0x98f15ce6), UINT64_C(0x98f15ce69bee13b7) },
    {  859U,  9U, UINT32_C(0x989633db), UINT64_C(0x989633db0b9f70f3) },
    {  863U,  9U, UINT32_C(0x97e12644), UINT64_C(0x97e126443a2430a6) },
    {  877U,  9U, UINT32_C(0x95747843), UINT64_C(0x95747843b8c67eaf) },
    {  881U,  9U, UINT32_C(0x94c6c186), UINT64_C(0x94c6c18689bc0129) },
    {  883U,  9U, UINT32_C(0x94707d3e), UINT64_C(0x94707d3ee9ad152a) },
    {  887U,  9U, UINT32_C(0x93c51f75), UINT64_C(0x93c51f75773281e0) },
    {  907U,  9U, UINT32_C(0x9082f6af), UINT64_C(0x9082f6af8f19af46) },
    {  911U,  9U, UINT32_C(0x8fe086e2), UINT64_C(0x8fe086e27e74568d) },
    {  919U,  9U, UINT32_C(0x8e9fe542), UINT64_C(0x8e9fe54205039f0f) },
    {  929U,  9U, UINT32_C(0x8d16df35), UINT64_C(0x8d16df352f1f238c) },
    {  937U,  9U, UINT32_C(0x8be27e39), UINT64_C(0x8be27e395fe5c588) },
    {  941U,  9U, UINT32_C(0x8b4a4519), UINT64_C(0x8b4a4519d847d24b) },
    {  947U,  9U, UINT32_C(0x8a6858aa), UINT64_C(0x8a6858aad8cd72e3) },
    {  953U,  9U, UINT32_C(0x8989447f), UINT64_C(0x8989447fdd9daee0) },
    {  967U,  9U, UINT32_C(0x878b841a), UINT64_C(0x878b841a793fcd2b) },
    {  971U,  9U, UINT32_C(0x86fc9296), UINT64_C(0x86fc9296472f314d) },
    {  977U,  9U, UINT32_C(0x86285a23), UINT64_C(0x86285a231c8f9730) },
    {  983U,  9U, UINT32_C(0x8556b8e7), UINT64_C(0x8556b8e74268b117) },
    {  991U,  9U, UINT32_C(0x84432a1b), UINT64_C(0x84432a1b61e7b7ab) },
    {  997U,  9U, UINT32_C(0x837765f0), UINT64_C(0x837765f0148aa7ed) },
    { 1009U,  9U, UINT32_C(0x81e722c2), UINT64_C(0x81e722c258cd00c2) },
    { 1013U,  9U, UINT32_C(0x8163d282), UINT64_C(0x8163d282e7fdfa70) },
    { 1019U,  9U, UINT32_C(0x80a0c8fb), UINT64_C(0x80a0c8fb3a088aad) },
    { 1021U,  9U, UINT32_C(0x80604836), UINT64_C(0x80604836289e76d9) }
};

/*
 * Theorem 2.1 precomputed 4D O0 quaternion tables (denom = 1) for p324_3,
 * p500_27, and p664_17. Every entry has a certified prime reduced norm
 * q_k = v0^2 + v1^2 + p_infty * (v2^2 + v3^2) exceeding 2^580 (p324_3),
 * 2^760 (p500_27), and 2^923 (p664_17).
 */
static const safe_sqisign_o0_gen128_t safe_sqisign_o0_table_p324_3[16] = {
    { {
        { UINT64_C(0x3a20c961a79b160d), UINT64_C(0x997c88aa6cfc58ce) },
        { UINT64_C(0x1395b8bcb219debd), UINT64_C(0x9c67ed553e99d6b5) },
        { UINT64_C(0xabcfe073b153992d), UINT64_C(0xc1b5421344846503) },
        { UINT64_C(0xf734d6073ffd5172), UINT64_C(0x943471ab4e732e33) }
    } },
    { {
        { UINT64_C(0x04a875fb81af5359), UINT64_C(0xb5f89200847751d6) },
        { UINT64_C(0x11db1166944e9bb1), UINT64_C(0xe48103cfb5ac1e6b) },
        { UINT64_C(0x27c9090919b488d8), UINT64_C(0xde4ca818d01de6f4) },
        { UINT64_C(0x930d4222439590ed), UINT64_C(0x9873fb67103a89e9) }
    } },
    { {
        { UINT64_C(0x9fd0fa5901d894a2), UINT64_C(0x9c079798379502f0) },
        { UINT64_C(0x20e73c45a7299a08), UINT64_C(0xa07a9bf80f0bd977) },
        { UINT64_C(0x08bfa56ed122131b), UINT64_C(0x9c5462e16e6636ee) },
        { UINT64_C(0x279b8e6627ce3a42), UINT64_C(0x900455522fdfd6d9) }
    } },
    { {
        { UINT64_C(0x6671a2cb4bd1f47f), UINT64_C(0xae9e5ab6e317c8d1) },
        { UINT64_C(0x4734c324be92177c), UINT64_C(0xe83707b7cb9d9585) },
        { UINT64_C(0x043562730c702f21), UINT64_C(0xf0dbfd211c80ee85) },
        { UINT64_C(0x27fe289ec4b36cf7), UINT64_C(0xa415c75badf19c80) }
    } },
    { {
        { UINT64_C(0xd134858c2f8fca37), UINT64_C(0x807f1bbc283ee244) },
        { UINT64_C(0x33fd70badc4e01de), UINT64_C(0xa750b5b4d0a21d50) },
        { UINT64_C(0x062bbe9dddb9c06c), UINT64_C(0xfbfad1bc7320d8fc) },
        { UINT64_C(0x8ff65aea503ab5e2), UINT64_C(0xf7d065054abc0886) }
    } },
    { {
        { UINT64_C(0x1c60ef2088fb8c43), UINT64_C(0x92836c6f86df82f5) },
        { UINT64_C(0x79f463daf9d5ff7a), UINT64_C(0xfc2b09bedef6a724) },
        { UINT64_C(0x841b59ca78cacb0c), UINT64_C(0xb65e4ec0b4e3c130) },
        { UINT64_C(0x9b2eeecdd0b1f6ba), UINT64_C(0xcf4c1892c8339679) }
    } },
    { {
        { UINT64_C(0x0c3fee8ca1d5656c), UINT64_C(0x86634278b04e3e71) },
        { UINT64_C(0xb4e3338543751b0e), UINT64_C(0xc464762932bc78e1) },
        { UINT64_C(0x340076ace3660d97), UINT64_C(0xeff9da131176c017) },
        { UINT64_C(0xcd697ce92b82378c), UINT64_C(0xbd8bed28a3d2ef3a) }
    } },
    { {
        { UINT64_C(0x0a96f5e49cf2005f), UINT64_C(0xd5a33b7e62d39797) },
        { UINT64_C(0x226fc73e7a4d8de2), UINT64_C(0xf3b64824deca7d1c) },
        { UINT64_C(0x8e9a61b47c1c047f), UINT64_C(0xb4ff3832586b510b) },
        { UINT64_C(0xc3a355b797d5f9f1), UINT64_C(0x899b210b7e3bd44c) }
    } },
    { {
        { UINT64_C(0x02503b1b5c3051ed), UINT64_C(0xbd4098885498f9b1) },
        { UINT64_C(0x20ef75d9d414cf9a), UINT64_C(0x87c9ea93d36936aa) },
        { UINT64_C(0x145f314a7419096e), UINT64_C(0xdf0ead9c1e01c18f) },
        { UINT64_C(0x0ee86b257c9bcae4), UINT64_C(0xc39f6caae5be3f27) }
    } },
    { {
        { UINT64_C(0xbcec1e0090934bc3), UINT64_C(0x9f6da69c7d03e8b5) },
        { UINT64_C(0x11f09867e2cd4f37), UINT64_C(0xba92c50526d8bcf5) },
        { UINT64_C(0x881cd83b0c3e90d7), UINT64_C(0xe7ab4a3cfc2dc7fb) },
        { UINT64_C(0xd4f8d606f6cab2bc), UINT64_C(0xaec0a491f9f4b8ab) }
    } },
    { {
        { UINT64_C(0x0a1f4b15df0627fc), UINT64_C(0xb48898c1742989ca) },
        { UINT64_C(0xc8043186358ce34e), UINT64_C(0xbb957316d8f69dbb) },
        { UINT64_C(0x0cd42b6adce2539a), UINT64_C(0xa4a2e9a069af5d97) },
        { UINT64_C(0xb7f108ea95557bc1), UINT64_C(0x8880572d0326388b) }
    } },
    { {
        { UINT64_C(0xb78573e0903fd131), UINT64_C(0xd65a023974086118) },
        { UINT64_C(0x366200714368ce79), UINT64_C(0xf641f73cb804f640) },
        { UINT64_C(0x5cff05210e32f033), UINT64_C(0xb1f79d09490714f8) },
        { UINT64_C(0xd67eebe84be00532), UINT64_C(0xa54286830e2fddd3) }
    } },
    { {
        { UINT64_C(0x7f15c44d463a96b2), UINT64_C(0xaaefad87bc531ad1) },
        { UINT64_C(0x6e3ffd2b2f9ac17f), UINT64_C(0xef5729b241802d9c) },
        { UINT64_C(0xca5341b1434caebd), UINT64_C(0xe466f0b6faeabc15) },
        { UINT64_C(0xd840fce1081029d1), UINT64_C(0x82f8724ae7e8311a) }
    } },
    { {
        { UINT64_C(0xf2cfca1622bd5318), UINT64_C(0xab12b263d1538c35) },
        { UINT64_C(0xf3c12d0abe3bc017), UINT64_C(0xd2e0bfa1fc6b65de) },
        { UINT64_C(0x4d5728c6389718f8), UINT64_C(0x8ac03b0e9488bdec) },
        { UINT64_C(0xdf4c3102c2ad4032), UINT64_C(0xa01758e281514384) }
    } },
    { {
        { UINT64_C(0xf483eb5ef8fc03d1), UINT64_C(0xa3fa538a77869760) },
        { UINT64_C(0x8ecae629cf01d253), UINT64_C(0x8a70c3afa0904bb5) },
        { UINT64_C(0xc4498b17bbf215d2), UINT64_C(0x9a89dab65fbb2d94) },
        { UINT64_C(0x7f956852e247cced), UINT64_C(0x8b4bfa5f220f1d27) }
    } },
    { {
        { UINT64_C(0xa12ffca74bce1928), UINT64_C(0xfc93a2b31387bbaf) },
        { UINT64_C(0x82e52496106289df), UINT64_C(0xc4d76db99d7e7164) },
        { UINT64_C(0x27e438278fe689fa), UINT64_C(0xd69a4d15f477a11e) },
        { UINT64_C(0x8fa41d7b2db6cad2), UINT64_C(0xa381adbb3b6d289e) }
    } }
};

static const safe_sqisign_o0_gen128_t safe_sqisign_o0_table_p500_27[16] = {
    { {
        { UINT64_C(0x22605f6923421eb3), UINT64_C(0xbf2e5a7caec3663d) },
        { UINT64_C(0x22476750096a0625), UINT64_C(0xee3e320777b41c6c) },
        { UINT64_C(0x4a8bc0f4438251d2), UINT64_C(0xf7ede101b9dd8339) },
        { UINT64_C(0x279b16ccc297952b), UINT64_C(0xe95542985c8a4afb) }
    } },
    { {
        { UINT64_C(0x836c07b8a047edc0), UINT64_C(0xeca6a6100c46d2c6) },
        { UINT64_C(0x9d55ec4dc72ed4e7), UINT64_C(0xae041335a11b6829) },
        { UINT64_C(0x10262777292e117e), UINT64_C(0xf0e24bb19b252982) },
        { UINT64_C(0x1bd101e225da3630), UINT64_C(0x885aaad63a4d5f6e) }
    } },
    { {
        { UINT64_C(0x39b029ff739353eb), UINT64_C(0xf7e7c7c6fa47860e) },
        { UINT64_C(0xde02656d761c04c1), UINT64_C(0x9b87dac755fc3aa2) },
        { UINT64_C(0x105b0dd86f5304d0), UINT64_C(0xc64cc1071d76d888) },
        { UINT64_C(0x56286a19be967b77), UINT64_C(0xeb6ac7bd1f729f36) }
    } },
    { {
        { UINT64_C(0x1ed525fd636faa6b), UINT64_C(0xe22fb80f24b3cf0b) },
        { UINT64_C(0x278bba466b544ca8), UINT64_C(0xe9f0d4abb0595d4a) },
        { UINT64_C(0x44f23115927868d4), UINT64_C(0x9b0998695878c2b1) },
        { UINT64_C(0x6e131a9486e0f50c), UINT64_C(0xb514a3ff6acde50b) }
    } },
    { {
        { UINT64_C(0x10afa9925b66b651), UINT64_C(0xfd2a0595ba63ab75) },
        { UINT64_C(0x6e384d4264e80d59), UINT64_C(0x9888873a58c8de49) },
        { UINT64_C(0xc5be7fa8d5f7a43e), UINT64_C(0xe96d251f7a73bebb) },
        { UINT64_C(0xb669441422575b7b), UINT64_C(0x88dd138a3507624c) }
    } },
    { {
        { UINT64_C(0xd844165143e1d9b9), UINT64_C(0xe75b01215f39da3b) },
        { UINT64_C(0x1b5227d297bfc48e), UINT64_C(0xfebbbed09300ad37) },
        { UINT64_C(0x483ee1e01d59cf12), UINT64_C(0xfbe39880e7e835a0) },
        { UINT64_C(0xd8f599f80be3817a), UINT64_C(0xbf1f6ea4a68a1136) }
    } },
    { {
        { UINT64_C(0xda547d0747181d76), UINT64_C(0xca391d31aebe9e82) },
        { UINT64_C(0x868e134045201aec), UINT64_C(0x88c7edd4c1445784) },
        { UINT64_C(0xd24a61d5cb6490e7), UINT64_C(0xf460cb20d1b84cf2) },
        { UINT64_C(0x07a573aac13c9a4a), UINT64_C(0xe2472cd3137854af) }
    } },
    { {
        { UINT64_C(0xb4e6aafeed754798), UINT64_C(0xd55bff8bbd09b1c1) },
        { UINT64_C(0xcf4946c57f5ff8be), UINT64_C(0xbcef91470c81fb9c) },
        { UINT64_C(0x6c9d35385238eb29), UINT64_C(0xc3e026cc376e3dc3) },
        { UINT64_C(0x050e158500708f7a), UINT64_C(0xe9bd2eda97651908) }
    } },
    { {
        { UINT64_C(0xbccc3f96bc5448eb), UINT64_C(0xb9b559927f026627) },
        { UINT64_C(0x7cf99cb3def5014c), UINT64_C(0x897c49caca6f127b) },
        { UINT64_C(0x6c09fcae7d5268ba), UINT64_C(0xbcf824c73da7e7ea) },
        { UINT64_C(0x5c86353f0b85f7a0), UINT64_C(0xcaa714e4173534f5) }
    } },
    { {
        { UINT64_C(0xddc61db17d943ef0), UINT64_C(0xa7b1308460a7e270) },
        { UINT64_C(0x19697f1f4bdd06d4), UINT64_C(0xbec75123ee65c57d) },
        { UINT64_C(0xd7a669cad53beb69), UINT64_C(0x8a03a412f60382d7) },
        { UINT64_C(0xb3f2a6bf37440dcc), UINT64_C(0xe38f158cb7188cf4) }
    } },
    { {
        { UINT64_C(0xfeb542608287fbcc), UINT64_C(0xe731a741b522d9ea) },
        { UINT64_C(0xac0328ad3344846c), UINT64_C(0x8fe466fef14400cd) },
        { UINT64_C(0x8b5ce693bc1f810a), UINT64_C(0x8987f9293fc483f5) },
        { UINT64_C(0x7837fa86d6908699), UINT64_C(0x92a29fea7fbb27c1) }
    } },
    { {
        { UINT64_C(0xe7c2055ef63c2840), UINT64_C(0xaaa4c6a75e521d0a) },
        { UINT64_C(0x1f5c118a1386575d), UINT64_C(0xd649e95c882a799a) },
        { UINT64_C(0xcedebebcf75c0dab), UINT64_C(0xd05d85e1e6cb3929) },
        { UINT64_C(0xa42ccee24f1abc31), UINT64_C(0xa54848f4b37d358a) }
    } },
    { {
        { UINT64_C(0xbde230d75546802e), UINT64_C(0xe3b8508cbb59c889) },
        { UINT64_C(0xef0d2b7bea3624c6), UINT64_C(0xe50b2dd9d5135bce) },
        { UINT64_C(0x9e77521dbd88cd2e), UINT64_C(0xd61dbbe84f194140) },
        { UINT64_C(0x71293d02229d2175), UINT64_C(0xe4813abc2130ad5a) }
    } },
    { {
        { UINT64_C(0x706943054010844c), UINT64_C(0x8101ef955ed065e6) },
        { UINT64_C(0x8aba864685bde7d2), UINT64_C(0xc0697aeaa1842f9f) },
        { UINT64_C(0xe139160c31cebd36), UINT64_C(0x93b5a67059cca1a7) },
        { UINT64_C(0x6e0e92cbcd38e011), UINT64_C(0xc8f621b2606b1e5f) }
    } },
    { {
        { UINT64_C(0xc2fa8fa6eefab4a8), UINT64_C(0xca7c2fcfd2e27ec1) },
        { UINT64_C(0xee2391248aa70964), UINT64_C(0xd92db32ed159ce89) },
        { UINT64_C(0xdc9d1dc51e288715), UINT64_C(0xb87e8b6585d5b010) },
        { UINT64_C(0x85ae147284bf82b6), UINT64_C(0x8b3afbd8b01261e1) }
    } },
    { {
        { UINT64_C(0x52ccdb6a78e2832a), UINT64_C(0xdf6693dec4c765e4) },
        { UINT64_C(0x2e567e7cd8e00d21), UINT64_C(0xddc759a383039505) },
        { UINT64_C(0x6467340b0618ed41), UINT64_C(0xe7b1a53ad6f11b59) },
        { UINT64_C(0xf9c7d0653a99528f), UINT64_C(0xbd75caa8acb3d975) }
    } }
};

static const safe_sqisign_o0_gen128_t safe_sqisign_o0_table_p664_17[16] = {
    { {
        { UINT64_C(0x7dc1086a35a958c0), UINT64_C(0xde189659ed98df09) },
        { UINT64_C(0x82821c33aed47fbe), UINT64_C(0xcaff1991379423be) },
        { UINT64_C(0xc891be28ef1ffcf6), UINT64_C(0xa81558e04d6a59d0) },
        { UINT64_C(0x21b818873780cb27), UINT64_C(0xf966319420479484) }
    } },
    { {
        { UINT64_C(0x5e12a5988e8471c4), UINT64_C(0xd63fdbcb5df6b5a9) },
        { UINT64_C(0x618e5e1551acf2ef), UINT64_C(0xeb33f7f3664ff551) },
        { UINT64_C(0xedd947981d715808), UINT64_C(0x9ed42c84e2172175) },
        { UINT64_C(0x97266858bfb9c0b8), UINT64_C(0x9abe4db4a6793c0e) }
    } },
    { {
        { UINT64_C(0x6edbc0bef632c938), UINT64_C(0xcd43ed02682b1fa1) },
        { UINT64_C(0x48f1b4c7d8057612), UINT64_C(0xbe03d1870b25401a) },
        { UINT64_C(0x3079319b350f3d04), UINT64_C(0xdb87c82e96044db1) },
        { UINT64_C(0xf70041c633235c09), UINT64_C(0xb66dd1a405bfc08c) }
    } },
    { {
        { UINT64_C(0xf0661208283d2f51), UINT64_C(0xeda48e069cf48a19) },
        { UINT64_C(0x0aeff24828137fff), UINT64_C(0xfab0fcd86840e4e5) },
        { UINT64_C(0xe93228a4b69eefdb), UINT64_C(0x84ac6ecf8c95af31) },
        { UINT64_C(0xeb4655c99e4fcd62), UINT64_C(0xd37c06858b8847aa) }
    } },
    { {
        { UINT64_C(0xe60d530449d860d5), UINT64_C(0xa0441107116d281d) },
        { UINT64_C(0x924346e48f8d01a8), UINT64_C(0xcd5c6b09c1396af4) },
        { UINT64_C(0x427dcd52ab332672), UINT64_C(0x84d274302dba1a63) },
        { UINT64_C(0xbc957c081fcb8512), UINT64_C(0xc5ff0eaa6e7e5eb5) }
    } },
    { {
        { UINT64_C(0x19fd79c9892abffe), UINT64_C(0xd2004ca72b603205) },
        { UINT64_C(0x158f735d044f4d80), UINT64_C(0xb88506c93496b6c0) },
        { UINT64_C(0x12a755173a80cc5b), UINT64_C(0x944726ecb363c85f) },
        { UINT64_C(0x7ff6112f2cd8601a), UINT64_C(0xaaeb567e3e295de0) }
    } },
    { {
        { UINT64_C(0xa8bc56a2fe855983), UINT64_C(0xafee37312982f3a5) },
        { UINT64_C(0xdbf40bbd68168095), UINT64_C(0xe2e3a3e4c4b47293) },
        { UINT64_C(0x5637eceec4bb5150), UINT64_C(0x9bd4863ba0f5d2f7) },
        { UINT64_C(0xb8da303767099bed), UINT64_C(0xdcca5227ef2c21af) }
    } },
    { {
        { UINT64_C(0xd5fc9d6143294e93), UINT64_C(0xa5848d81e7556d22) },
        { UINT64_C(0x212f192f2207a88e), UINT64_C(0xadc0b04fc9bf8e33) },
        { UINT64_C(0x0ba9c51b8c5a46db), UINT64_C(0xa288b4ada83376e5) },
        { UINT64_C(0x4acf37935fa44b3d), UINT64_C(0xb7232f05a603d522) }
    } },
    { {
        { UINT64_C(0x2753d52e782398b3), UINT64_C(0xce1ce6feb945e3b1) },
        { UINT64_C(0xafd686bf1c9e8653), UINT64_C(0xcc3d914073ec67ed) },
        { UINT64_C(0x471e36344378b8fc), UINT64_C(0xa8208ecfaaeda570) },
        { UINT64_C(0xb7c809766a9ba1cf), UINT64_C(0xc4305944a41fc2ec) }
    } },
    { {
        { UINT64_C(0x75958d821ef09428), UINT64_C(0xcb872e788ffc40ed) },
        { UINT64_C(0x5314b3be02d5491d), UINT64_C(0xf3572e26da7b9d95) },
        { UINT64_C(0x8882e98d98d316ab), UINT64_C(0xcf45231a6b6b1af3) },
        { UINT64_C(0xe060badf79bd4689), UINT64_C(0xbbdefa9e4cba73dd) }
    } },
    { {
        { UINT64_C(0x33019ca9801441d1), UINT64_C(0xd1be312c8b5fdf36) },
        { UINT64_C(0xa6b1efeceffb9b7b), UINT64_C(0x8d1ee45055503d58) },
        { UINT64_C(0x03c90103b4cf7c0f), UINT64_C(0xe66ead82db8edfb6) },
        { UINT64_C(0x458da2b2b88d8690), UINT64_C(0xcd8fc3199eaeda42) }
    } },
    { {
        { UINT64_C(0x50b1f93297ddef7f), UINT64_C(0xbce0b228c87f1c56) },
        { UINT64_C(0x9338038376eb7b44), UINT64_C(0x83081589487408ac) },
        { UINT64_C(0x544b6116bdedaa3b), UINT64_C(0xcbaf757c45922c58) },
        { UINT64_C(0x23ca5231e4a3e773), UINT64_C(0x893299b5f8031fcc) }
    } },
    { {
        { UINT64_C(0xe2f9403ee8209646), UINT64_C(0xde6ca242f49d1316) },
        { UINT64_C(0x32dbe6575a793cc6), UINT64_C(0xcb301d8f2906f1ef) },
        { UINT64_C(0xa3041ba19fb79974), UINT64_C(0xe3996960d06b9c23) },
        { UINT64_C(0x4b6b158a4a1b4ba5), UINT64_C(0xf14d9497b65ce97e) }
    } },
    { {
        { UINT64_C(0xcc00d5fe65f90e1b), UINT64_C(0xf30286dbc2ae0ef3) },
        { UINT64_C(0xa629fa750ac2e723), UINT64_C(0xae44c621c2c48469) },
        { UINT64_C(0xb8971ec3c13e2894), UINT64_C(0xf454fec4ab3b9a52) },
        { UINT64_C(0x58280e54d2cda611), UINT64_C(0xe7b8e72536160a12) }
    } },
    { {
        { UINT64_C(0x52827f492917f981), UINT64_C(0xa60a000b42a5d606) },
        { UINT64_C(0x0b607c1457372a42), UINT64_C(0x9062abbf3a43c250) },
        { UINT64_C(0xd5ab8fbb03f6fe51), UINT64_C(0x9482cedae3d814af) },
        { UINT64_C(0xf9764ccc46a9189b), UINT64_C(0xdeac0d27099f6f8f) }
    } },
    { {
        { UINT64_C(0x0c22555aa210a255), UINT64_C(0xf953254083513287) },
        { UINT64_C(0xe2adc0c27f397bdc), UINT64_C(0x8b8114efca61ca9f) },
        { UINT64_C(0xc129f971f8acb344), UINT64_C(0xc16c034c20cafafe) },
        { UINT64_C(0x2345bd67b4d4d2d6), UINT64_C(0xc86977fdd70a340c) }
    } }
};

/* =========================================================================
 * Internal Constant-Time Limb Helpers (Zero Divisions, Zero Variable Shifts)
 * ========================================================================= */

#define SQI_WIDE_LIMBS (2 * SAFE_SQISIGN_NLIMBS + 4)

static int sqi_int_max(int a, int b) {
    return (a > b) ? a : b;
}

static int sqi_int_min(int a, int b) {
    return (a < b) ? a : b;
}

static int sqi_clamp_bitlen(int b) {
    if (b < 1) {
        return 1;
    }
    if (b > SAFE_SQISIGN_MAX_BITS) {
        return SAFE_SQISIGN_MAX_BITS;
    }
    return b;
}

static int sqi_limbs_for_bits(int b) {
    int cb = sqi_clamp_bitlen(b);
    int limbs = (int)(((unsigned)cb + 63U) >> 6U);
    if (limbs < 1) {
        return 1;
    }
    if (limbs > SAFE_SQISIGN_NLIMBS) {
        return SAFE_SQISIGN_NLIMBS;
    }
    return limbs;
}

static uint64_t sqi_sign_mask(const safe_sqisign_ibz_t *a) {
    int la = sqi_limbs_for_bits(a->bitlen);
    uint64_t sbit = a->limbs[la - 1] >> 63;
    return SAFE_PQC_BARRIER_U64(UINT64_C(0) - sbit);
}

static void mp_zero(uint64_t *w, int len) {
    int i;
    for (i = 0; i < len; i++) {
        w[i] = UINT64_C(0);
    }
}

static void mp_copy(uint64_t *dst, const uint64_t *src, int len) {
    int i;
    for (i = 0; i < len; i++) {
        dst[i] = src[i];
    }
}

static void mp_cmov(uint64_t *dst, const uint64_t *src, int len, uint64_t mask) {
    uint64_t m = SAFE_PQC_BARRIER_U64(mask);
    int i;
    for (i = 0; i < len; i++) {
        dst[i] ^= (dst[i] ^ src[i]) & m;
    }
}

static void mp_cswap(uint64_t *a, uint64_t *b, int len, uint64_t mask) {
    uint64_t m = SAFE_PQC_BARRIER_U64(mask);
    int i;
    for (i = 0; i < len; i++) {
        uint64_t t = (a[i] ^ b[i]) & m;
        a[i] ^= t;
        b[i] ^= t;
    }
}

static uint64_t mp_is_zero_mask(const uint64_t *a, int len) {
    uint64_t acc = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        acc |= a[i];
    }
    return safe_pqc_ct_is_zero_u64(acc);
}

static uint64_t mp_is_one_mask(const uint64_t *a, int len) {
    uint64_t acc = a[0] ^ UINT64_C(1);
    int i;
    for (i = 1; i < len; i++) {
        acc |= a[i];
    }
    return safe_pqc_ct_is_zero_u64(acc);
}

static uint64_t mp_eq_mask(const uint64_t *a, const uint64_t *b, int len) {
    uint64_t acc = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        acc |= a[i] ^ b[i];
    }
    return safe_pqc_ct_is_zero_u64(acc);
}

static uint64_t mp_lt_unsigned_mask(const uint64_t *a, const uint64_t *b, int len) {
    uint64_t borrow = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        (void)safe_pqc_sub64_borrow(a[i], b[i], borrow, &borrow);
    }
    return SAFE_PQC_BARRIER_U64(UINT64_C(0) - borrow);
}

static uint64_t mp_add(uint64_t *r, const uint64_t *a, const uint64_t *b, int len) {
    uint64_t carry = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        r[i] = safe_pqc_add64_carry(a[i], b[i], carry, &carry);
    }
    return carry;
}

static uint64_t mp_sub(uint64_t *r, const uint64_t *a, const uint64_t *b, int len) {
    uint64_t borrow = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        r[i] = safe_pqc_sub64_borrow(a[i], b[i], borrow, &borrow);
    }
    return borrow;
}

static void mp_cneg(uint64_t *out, const uint64_t *a, int len, uint64_t mask) {
    uint64_t m = SAFE_PQC_BARRIER_U64(mask);
    uint64_t carry = m & UINT64_C(1);
    int i;
    for (i = 0; i < len; i++) {
        out[i] = safe_pqc_add64_carry(a[i] ^ m, UINT64_C(0), carry, &carry);
    }
}

/* Extracts unsigned magnitude |a| of an ibz into mag[0..len-1], returning sign mask. */
static uint64_t ibz_to_abs_limbs(uint64_t *mag, int len, const safe_sqisign_ibz_t *a) {
    int la = sqi_limbs_for_bits(a->bitlen);
    uint64_t s_mask = sqi_sign_mask(a);
    int i;
    for (i = 0; i < len; i++) {
        mag[i] = (i < la) ? a->limbs[i] : s_mask;
    }
    mp_cneg(mag, mag, len, s_mask);
    return s_mask;
}

static unsigned mp_bitsize_ct(const uint64_t *a, int len) {
    uint64_t top_word = UINT64_C(0);
    uint64_t top_idx = UINT64_C(0);
    uint64_t found = UINT64_C(0);
    int i;
    for (i = len - 1; i >= 0; i--) {
        uint64_t w = a[i];
        uint64_t nz = ~safe_pqc_ct_is_zero_u64(w);
        uint64_t take = SAFE_PQC_BARRIER_U64(nz & ~found);
        top_word = safe_pqc_ct_select_u64(take, w, top_word);
        top_idx = safe_pqc_ct_select_u64(take, (uint64_t)(unsigned)i, top_idx);
        found |= nz;
    }
    return (unsigned)(top_idx * UINT64_C(64)) + (64U - safe_pqc_ct_clz64(top_word));
}

static unsigned mp_two_adic_ct(const uint64_t *a, int len) {
    uint64_t result = UINT64_C(0);
    uint64_t found = UINT64_C(0);
    int i;
    for (i = 0; i < len; i++) {
        uint64_t w = a[i];
        uint64_t nz = ~safe_pqc_ct_is_zero_u64(w);
        uint64_t lsb = w & (UINT64_C(0) - w);
        uint64_t tz = (uint64_t)(63U - safe_pqc_ct_clz64(lsb)) & nz;
        uint64_t cand = (uint64_t)(unsigned)i * UINT64_C(64) + tz;
        uint64_t take = SAFE_PQC_BARRIER_U64(nz & ~found);
        result = safe_pqc_ct_select_u64(take, cand, result);
        found |= nz;
    }
    return (unsigned)result;
}

/*
 * Two-stage logarithmic constant-time left barrel shift using only immediate
 * compile-time shift distances (zero runtime variable shifts on 32-bit targets).
 */
#define MP_SHL_SUBPASS(arr, len, bit_mask, S)                                   \
    do {                                                                        \
        uint64_t m_ = SAFE_PQC_BARRIER_U64(bit_mask);                           \
        int idx_;                                                               \
        for (idx_ = (len) - 1; idx_ > 0; idx_--) {                              \
            uint64_t sh_ = ((arr)[idx_] << (S)) | ((arr)[idx_ - 1] >> (64 - (S))); \
            (arr)[idx_] = safe_pqc_ct_select_u64(m_, sh_, (arr)[idx_]);         \
        }                                                                       \
        (arr)[0] = safe_pqc_ct_select_u64(m_, (arr)[0] << (S), (arr)[0]);       \
    } while (0)

#define MP_SHR_SUBPASS(arr, len, bit_mask, S)                                   \
    do {                                                                        \
        uint64_t m_ = SAFE_PQC_BARRIER_U64(bit_mask);                           \
        int idx_;                                                               \
        for (idx_ = 0; idx_ < (len) - 1; idx_++) {                              \
            uint64_t sh_ = ((arr)[idx_] >> (S)) | ((arr)[idx_ + 1] << (64 - (S))); \
            (arr)[idx_] = safe_pqc_ct_select_u64(m_, sh_, (arr)[idx_]);         \
        }                                                                       \
        (arr)[(len) - 1] = safe_pqc_ct_select_u64(m_, (arr)[(len) - 1] >> (S), (arr)[(len) - 1]); \
    } while (0)

static void mp_ct_shl_bits(uint64_t *x, int len, uint32_t shift) {
    uint64_t valid = safe_pqc_ct_mask64_from_u32(
        safe_pqc_ct_lt_u32(shift, (uint32_t)len * 64U)
    );
    uint32_t wshift = shift >> 6U;
    unsigned q;
    int i;

    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 0U) & 1U), 1);
    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 1U) & 1U), 2);
    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 2U) & 1U), 4);
    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 3U) & 1U), 8);
    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 4U) & 1U), 16);
    MP_SHL_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 5U) & 1U), 32);

    for (q = 0U; (1 << q) < len; q++) {
        int step = 1 << q;
        uint64_t m = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)((wshift >> q) & 1U));
        for (i = len - 1; i >= 0; i--) {
            uint64_t src = (i >= step) ? x[i - step] : UINT64_C(0);
            x[i] = safe_pqc_ct_select_u64(m, src, x[i]);
        }
    }

    for (i = 0; i < len; i++) {
        x[i] &= valid;
    }
}

static void mp_ct_shr_bits(uint64_t *x, int len, uint32_t shift) {
    uint64_t valid = safe_pqc_ct_mask64_from_u32(
        safe_pqc_ct_lt_u32(shift, (uint32_t)len * 64U)
    );
    uint32_t wshift = shift >> 6U;
    unsigned q;
    int i;

    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 0U) & 1U), 1);
    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 1U) & 1U), 2);
    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 2U) & 1U), 4);
    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 3U) & 1U), 8);
    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 4U) & 1U), 16);
    MP_SHR_SUBPASS(x, len, UINT64_C(0) - (uint64_t)((shift >> 5U) & 1U), 32);

    for (q = 0U; (1 << q) < len; q++) {
        int step = 1 << q;
        uint64_t m = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)((wshift >> q) & 1U));
        for (i = 0; i < len; i++) {
            uint64_t src = (i + step < len) ? x[i + step] : UINT64_C(0);
            x[i] = safe_pqc_ct_select_u64(m, src, x[i]);
        }
    }

    for (i = 0; i < len; i++) {
        x[i] &= valid;
    }
}

/* Arithmetic right shift of signed len-limb two's-complement array by s in [1, 62]. */
static void mp_asr_public_small(uint64_t *x, int len, unsigned s) {
    uint64_t sign_fill = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (x[len - 1] >> 63));
    uint32_t rs = (uint32_t)s;
    uint32_t ls = 64U - rs;
    int i;
    for (i = 0; i < len - 1; i++) {
        x[i] = safe_pqc_ct_shr64(x[i], rs) | safe_pqc_ct_shl64(x[i + 1], ls);
    }
    x[len - 1] = safe_pqc_ct_shr64(x[len - 1], rs) | safe_pqc_ct_shl64(sign_fill, ls);
}

/* Unsigned schoolbook multiplication prod[0..alen+blen-1] = a * b (constant-time). */
static void mp_mul_unsigned_ct(
    uint64_t *prod,
    int prod_cap,
    const uint64_t *a,
    int alen,
    const uint64_t *b,
    int blen
) {
    int i;
    int j;
    mp_zero(prod, prod_cap);
    for (i = 0; i < alen; i++) {
        uint64_t carry = UINT64_C(0);
        uint64_t ai = a[i];
        int jmax = sqi_int_min(blen, prod_cap - i);
        for (j = 0; j < jmax; j++) {
            uint64_t hi;
            uint64_t lo;
            uint64_t c1;
            uint64_t c2;
            safe_pqc_mul64_u128(ai, b[j], &hi, &lo);
            lo = safe_pqc_add64_carry(lo, prod[i + j], UINT64_C(0), &c1);
            hi += c1;
            lo = safe_pqc_add64_carry(lo, carry, UINT64_C(0), &c2);
            carry = hi + c2;
            prod[i + j] = lo;
        }
        if (i + jmax < prod_cap) {
            prod[i + jmax] = carry;
        }
    }
}

/*
 * Fixed-schedule multi-limb unsigned restoring division:
 * divides u[0..ulen-1] by v[0..vlen-1] (v != 0), writing q[0..ulen-1] (if non-NULL)
 * and r[0..vlen-1] (if non-NULL) using strictly constant shifts (<< 1, >> 63).
 */
static void mp_ct_divmod_unsigned(
    uint64_t *q,
    uint64_t *r,
    const uint64_t *u,
    int ulen,
    const uint64_t *v,
    int vlen
) {
    uint64_t rem[SQI_WIDE_LIMBS];
    uint64_t diff[SQI_WIDE_LIMBS];
    int li;
    unsigned bit;
    int j;

    mp_zero(rem, vlen);
    if (q != NULL) {
        mp_zero(q, ulen);
    }

    for (li = ulen - 1; li >= 0; li--) {
        uint64_t cur = u[li];
        uint64_t q_word = UINT64_C(0);
        for (bit = 0U; bit < 64U; bit++) {
            uint64_t in_bit = cur >> 63;
            uint64_t carry = rem[vlen - 1] >> 63;
            uint64_t borrow = UINT64_C(0);
            uint64_t take;
            uint64_t mask;

            cur <<= 1;
            for (j = vlen - 1; j > 0; j--) {
                rem[j] = (rem[j] << 1) | (rem[j - 1] >> 63);
            }
            rem[0] = (rem[0] << 1) | in_bit;

            for (j = 0; j < vlen; j++) {
                diff[j] = safe_pqc_sub64_borrow(rem[j], v[j], borrow, &borrow);
            }
            take = carry | (borrow ^ UINT64_C(1));
            mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
            for (j = 0; j < vlen; j++) {
                rem[j] ^= (rem[j] ^ diff[j]) & mask;
            }
            q_word = (q_word << 1) | take;
        }
        if (q != NULL) {
            q[li] = q_word;
        }
    }

    if (r != NULL) {
        mp_copy(r, rem, vlen);
    }
    safe_pqc_zeroize(rem, sizeof(rem));
    safe_pqc_zeroize(diff, sizeof(diff));
}

/* =========================================================================
 * Foundational Public ibz Initialization, Serialization, and Basic Arithmetic
 * ========================================================================= */

void safe_sqisign_ibz_init(safe_sqisign_ibz_t *x) {
    mp_zero(x->limbs, SAFE_SQISIGN_NLIMBS);
    x->bitlen = 1;
}

void safe_sqisign_ibz_zeroize(safe_sqisign_ibz_t *x) {
    safe_pqc_zeroize(x, sizeof(*x));
    x->bitlen = 1;
}

void safe_sqisign_ibz_set(safe_sqisign_ibz_t *a, int64_t x, int bitlen) {
    uint32_t le0 = safe_pqc_ct_le_i32((int32_t)bitlen, 0);
    uint32_t gt_max = safe_pqc_ct_lt_i32((int32_t)SAFE_SQISIGN_MAX_BITS, (int32_t)bitlen);
    uint32_t b = safe_pqc_ct_select_u32(
        le0,
        1U,
        safe_pqc_ct_select_u32(gt_max, (uint32_t)SAFE_SQISIGN_MAX_BITS, (uint32_t)bitlen)
    );
    uint32_t nlimbs = (b + 63U) >> 6U;
    uint32_t lt64 = safe_pqc_ct_lt_u32(b, 64U);
    uint32_t eq64 = safe_pqc_ct_eq_u32(b, 64U);
    uint64_t lt64_m = safe_pqc_ct_mask64_from_u32(lt64);
    uint64_t eq64_m = safe_pqc_ct_mask64_from_u32(eq64);
    uint64_t le0_m = safe_pqc_ct_mask64_from_u32(le0);
    uint64_t ux = (uint64_t)x & ~le0_m;
    uint64_t mask_b = safe_pqc_ct_select_u64(
        lt64_m,
        safe_pqc_ct_shl64(UINT64_C(1), b) - UINT64_C(1),
        UINT64_MAX
    );
    uint64_t half_b = safe_pqc_ct_shl64(UINT64_C(1), (b - 1U) & 63U);
    uint64_t low = ux & mask_b;
    uint64_t is_min_neg = (lt64_m | eq64_m) & safe_pqc_ct_eq_u64(low, half_b);
    uint64_t sign_bit = safe_pqc_ct_select_u64(
        lt64_m,
        safe_pqc_ct_shr64(low, (b - 1U) & 63U) & UINT64_C(1),
        (ux >> 63) & UINT64_C(1)
    );
    uint64_t sign_ext = SAFE_PQC_BARRIER_U64(UINT64_C(0) - sign_bit) & ~is_min_neg;
    uint64_t limb0 = (low | (sign_ext & ~mask_b)) & ~is_min_neg;
    uint32_t i;

    a->limbs[0] = limb0;
    for (i = 1U; i < (uint32_t)SAFE_SQISIGN_NLIMBS; i++) {
        uint64_t active = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_lt_u32(i, nlimbs));
        a->limbs[i] = sign_ext & active;
    }
    a->bitlen = (int)b;
}

void safe_sqisign_ibz_set_u64(safe_sqisign_ibz_t *a, uint64_t x, int bitlen) {
    uint32_t lt65 = safe_pqc_ct_lt_i32((int32_t)bitlen, 65);
    uint32_t gt_max = safe_pqc_ct_lt_i32((int32_t)SAFE_SQISIGN_MAX_BITS, (int32_t)bitlen);
    uint32_t b = safe_pqc_ct_select_u32(
        lt65,
        65U,
        safe_pqc_ct_select_u32(gt_max, (uint32_t)SAFE_SQISIGN_MAX_BITS, (uint32_t)bitlen)
    );
    mp_zero(a->limbs, SAFE_SQISIGN_NLIMBS);
    a->limbs[0] = x;
    a->bitlen = (int)b;
}

int32_t safe_sqisign_ibz_get(const safe_sqisign_ibz_t *a) {
    return (int32_t)(uint32_t)(a->limbs[0] & UINT64_C(0xffffffff));
}

void safe_sqisign_ibz_copy(safe_sqisign_ibz_t *target, const safe_sqisign_ibz_t *value) {
    int lv = sqi_limbs_for_bits(value->bitlen);
    int i;
    for (i = 0; i < lv; i++) {
        target->limbs[i] = value->limbs[i];
    }
    for (i = lv; i < SAFE_SQISIGN_NLIMBS; i++) {
        target->limbs[i] = UINT64_C(0);
    }
    target->bitlen = sqi_clamp_bitlen(value->bitlen);
}

void safe_sqisign_ibz_cswap(safe_sqisign_ibz_t *a, safe_sqisign_ibz_t *b, uint64_t cond) {
    uint64_t m = SAFE_PQC_BARRIER_U64(cond);
    uint32_t m32 = (uint32_t)m;
    uint32_t tb;
    mp_cswap(a->limbs, b->limbs, SAFE_SQISIGN_NLIMBS, m);
    tb = m32 & ((uint32_t)a->bitlen ^ (uint32_t)b->bitlen);
    a->bitlen = (int)((uint32_t)a->bitlen ^ tb);
    b->bitlen = (int)((uint32_t)b->bitlen ^ tb);
}

void safe_sqisign_ibz_swap(safe_sqisign_ibz_t *a, safe_sqisign_ibz_t *b) {
    safe_sqisign_ibz_cswap(a, b, UINT64_MAX);
}

int safe_sqisign_ibz_get_bound(const safe_sqisign_ibz_t *x) {
    return x->bitlen;
}

void safe_sqisign_ibz_set_bound_ct(safe_sqisign_ibz_t *a, int bitlen) {
    int target_b = (bitlen <= 0) ? 0 : bitlen;
    if (target_b > SAFE_SQISIGN_MAX_BITS) {
        target_b = SAFE_SQISIGN_MAX_BITS;
    }
    if (target_b == 0) {
        safe_sqisign_ibz_init(a);
        return;
    }
    if (target_b >= a->bitlen) {
        int n0 = sqi_limbs_for_bits(a->bitlen);
        int n1 = sqi_limbs_for_bits(target_b);
        uint64_t sign_fill = sqi_sign_mask(a);
        int i;
        for (i = n0; i < n1; i++) {
            a->limbs[i] = sign_fill;
        }
        a->bitlen = target_b;
    } else {
        int n1 = sqi_limbs_for_bits(target_b);
        int b = target_b - 64 * (n1 - 1);
        uint64_t mask_p = (b >= 64) ? UINT64_MAX : (safe_pqc_ct_shl64(UINT64_C(1), (uint32_t)b) - UINT64_C(1));
        uint64_t top_bit = safe_pqc_ct_shr64(a->limbs[n1 - 1], (uint32_t)(b - 1)) & UINT64_C(1);
        uint64_t signmask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - top_bit);
        uint64_t low_acc = a->limbs[n1 - 1] & (mask_p >> 1);
        uint64_t is_min_neg;
        int i;

        for (i = 0; i < n1 - 1; i++) {
            low_acc |= a->limbs[i];
        }
        a->limbs[n1 - 1] = (a->limbs[n1 - 1] & mask_p) | (signmask & ~mask_p);
        for (i = n1; i < SAFE_SQISIGN_NLIMBS; i++) {
            a->limbs[i] = UINT64_C(0);
        }
        /* Fold -2^(target_b - 1) to zero in constant time per mp.h specification. */
        is_min_neg = signmask & safe_pqc_ct_is_zero_u64(low_acc);
        for (i = 0; i < n1; i++) {
            a->limbs[i] &= ~is_min_neg;
        }
        a->bitlen = target_b;
    }
}

void safe_sqisign_ibz_copy_bits_ct(
    safe_sqisign_ibz_t *target,
    const safe_sqisign_digit_t *source,
    int bitlen
) {
    int b = (bitlen < 0) ? 0 : bitlen;
    int n;
    int n1;
    int i;
    if (b + 1 > SAFE_SQISIGN_MAX_BITS) {
        b = SAFE_SQISIGN_MAX_BITS - 1;
    }
    n = (b == 0) ? 0 : (int)(((unsigned)b + 63U) >> 6U);
    target->bitlen = b + 1;
    n1 = sqi_limbs_for_bits(target->bitlen);
    for (i = 0; i < n; i++) {
        target->limbs[i] = source[i];
    }
    for (i = n; i < SAFE_SQISIGN_NLIMBS; i++) {
        target->limbs[i] = UINT64_C(0);
    }
    if (n1 == n && n1 > 0) {
        int j = b - 64 * (n1 - 1);
        uint64_t mask = safe_pqc_ct_shl64(UINT64_C(1), (uint32_t)j) - UINT64_C(1);
        target->limbs[n1 - 1] &= mask;
    }
}

void safe_sqisign_ibz_copy_digits_ct(
    safe_sqisign_ibz_t *target,
    const safe_sqisign_digit_t *source,
    int numwords
) {
    safe_sqisign_ibz_copy_bits_ct(target, source, numwords * 64);
}

void safe_sqisign_ibz_to_digits_ct(
    safe_sqisign_digit_t *target,
    const safe_sqisign_ibz_t *source
) {
    int nwords = sqi_limbs_for_bits(source->bitlen);
    int i;
    for (i = 0; i < nwords; i++) {
        target[i] = source->limbs[i];
    }
}

void safe_sqisign_ibz_to_digits_bounded_ct(
    safe_sqisign_digit_t *target,
    size_t target_words,
    const safe_sqisign_ibz_t *source
) {
    size_t nwords = (size_t)(unsigned)sqi_limbs_for_bits(source->bitlen);
    size_t i;
    for (i = 0U; i < target_words; i++) {
        target[i] = (i < nwords) ? source->limbs[i] : UINT64_C(0);
    }
}

void safe_sqisign_ibz_add_ct(
    safe_sqisign_ibz_t *sum,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    uint64_t a_hi = sqi_sign_mask(a);
    uint64_t b_hi = sqi_sign_mask(b);
    int n = sqi_clamp_bitlen(sqi_int_max(a->bitlen, b->bitlen) + 1);
    int ln = sqi_limbs_for_bits(n);
    uint64_t carry = UINT64_C(0);
    int i;

    for (i = 0; i < ln; i++) {
        uint64_t aw = (i < la) ? a->limbs[i] : a_hi;
        uint64_t bw = (i < lb) ? b->limbs[i] : b_hi;
        sum->limbs[i] = safe_pqc_add64_carry(aw, bw, carry, &carry);
    }
    for (i = ln; i < SAFE_SQISIGN_NLIMBS; i++) {
        sum->limbs[i] = UINT64_C(0);
    }
    sum->bitlen = n;
}

void safe_sqisign_ibz_sub_ct(
    safe_sqisign_ibz_t *diff,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    uint64_t a_hi = sqi_sign_mask(a);
    uint64_t b_hi = sqi_sign_mask(b);
    int n = sqi_clamp_bitlen(sqi_int_max(a->bitlen, b->bitlen) + 1);
    int ln = sqi_limbs_for_bits(n);
    uint64_t borrow = UINT64_C(0);
    int i;

    for (i = 0; i < ln; i++) {
        uint64_t aw = (i < la) ? a->limbs[i] : a_hi;
        uint64_t bw = (i < lb) ? b->limbs[i] : b_hi;
        diff->limbs[i] = safe_pqc_sub64_borrow(aw, bw, borrow, &borrow);
    }
    for (i = ln; i < SAFE_SQISIGN_NLIMBS; i++) {
        diff->limbs[i] = UINT64_C(0);
    }
    diff->bitlen = n;
}

void safe_sqisign_ibz_cneg_ct(
    safe_sqisign_ibz_t *out,
    const safe_sqisign_ibz_t *a,
    uint64_t mask
) {
    int n = sqi_clamp_bitlen(a->bitlen);
    int ln = sqi_limbs_for_bits(n);
    int i;
    mp_cneg(out->limbs, a->limbs, ln, mask);
    for (i = ln; i < SAFE_SQISIGN_NLIMBS; i++) {
        out->limbs[i] = UINT64_C(0);
    }
    out->bitlen = n;
}

void safe_sqisign_ibz_neg_ct(safe_sqisign_ibz_t *neg, const safe_sqisign_ibz_t *a) {
    safe_sqisign_ibz_cneg_ct(neg, a, UINT64_MAX);
}

void safe_sqisign_ibz_abs_ct(safe_sqisign_ibz_t *abs_out, const safe_sqisign_ibz_t *a) {
    safe_sqisign_ibz_cneg_ct(abs_out, a, sqi_sign_mask(a));
}

void safe_sqisign_ibz_mul_ct(
    safe_sqisign_ibz_t *prod,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t m1;
    safe_sqisign_ibz_t m2;
    safe_sqisign_ibz_t res;
    uint64_t s1 = sqi_sign_mask(a);
    uint64_t s2 = sqi_sign_mask(b);
    int n = sqi_clamp_bitlen(a->bitlen + b->bitlen - 1);
    int n1;
    int n2;

    safe_sqisign_ibz_cneg_ct(&m1, a, s1);
    safe_sqisign_ibz_cneg_ct(&m2, b, s2);
    n1 = sqi_limbs_for_bits(m1.bitlen);
    n2 = sqi_limbs_for_bits(m2.bitlen);

    mp_mul_unsigned_ct(res.limbs, SAFE_SQISIGN_NLIMBS, m1.limbs, n1, m2.limbs, n2);
    res.bitlen = n;
    safe_sqisign_ibz_cneg_ct(prod, &res, s1 ^ s2);

    safe_pqc_zeroize(&m1, sizeof(m1));
    safe_pqc_zeroize(&m2, sizeof(m2));
    safe_pqc_zeroize(&res, sizeof(res));
}

void safe_sqisign_ibz_div_2exp_ct(
    safe_sqisign_ibz_t *quotient,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
) {
    int la = sqi_limbs_for_bits(a->bitlen);
    uint64_t s_fill = sqi_sign_mask(a);
    safe_sqisign_ibz_t tmp;
    uint32_t iexp = (exp > (uint32_t)SAFE_SQISIGN_MAX_BITS) ? (uint32_t)SAFE_SQISIGN_MAX_BITS : exp;
    int wshift = (int)(iexp >> 6U);
    uint32_t bshift = iexp & 63U;
    int out_blen = ((int)iexp < a->bitlen) ? (a->bitlen - (int)iexp) : 1;
    int lout = sqi_limbs_for_bits(out_blen);
    int i;

    safe_sqisign_ibz_init(&tmp);
    for (i = 0; i < lout; i++) {
        int s0 = i + wshift;
        int s1 = s0 + 1;
        uint64_t lo = (s0 < la) ? a->limbs[s0] : s_fill;
        uint64_t hi = (s1 < la) ? a->limbs[s1] : s_fill;
        if (bshift == 0U) {
            tmp.limbs[i] = lo;
        } else {
            tmp.limbs[i] = safe_pqc_ct_shr64(lo, bshift) | safe_pqc_ct_shl64(hi, 64U - bshift);
        }
    }
    tmp.bitlen = out_blen;
    safe_sqisign_ibz_copy(quotient, &tmp);
    safe_pqc_zeroize(&tmp, sizeof(tmp));
}

void safe_sqisign_ibz_mul_2exp_ct(
    safe_sqisign_ibz_t *product,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
) {
    safe_sqisign_ibz_t tmp;
    uint32_t iexp = (exp > (uint32_t)SAFE_SQISIGN_MAX_BITS) ? (uint32_t)SAFE_SQISIGN_MAX_BITS : exp;
    int out_blen = sqi_clamp_bitlen(sqi_clamp_bitlen(a->bitlen) + (int)iexp);
    int lout = sqi_limbs_for_bits(out_blen);
    int wshift = (int)(iexp >> 6U);
    uint32_t bshift = iexp & 63U;
    int i;

    safe_sqisign_ibz_copy(&tmp, a);
    safe_sqisign_ibz_set_bound_ct(&tmp, out_blen);
    for (i = lout - 1; i >= 0; i--) {
        int s0 = i - wshift;
        int s1 = s0 - 1;
        uint64_t lo = (s0 >= 0 && s0 < SAFE_SQISIGN_NLIMBS) ? tmp.limbs[s0] : UINT64_C(0);
        uint64_t hi = (s1 >= 0 && s1 < SAFE_SQISIGN_NLIMBS) ? tmp.limbs[s1] : UINT64_C(0);
        if (bshift == 0U) {
            tmp.limbs[i] = lo;
        } else {
            tmp.limbs[i] = safe_pqc_ct_shl64(lo, bshift) | safe_pqc_ct_shr64(hi, 64U - bshift);
        }
    }
    safe_sqisign_ibz_copy(product, &tmp);
    safe_pqc_zeroize(&tmp, sizeof(tmp));
}

void safe_sqisign_ibz_mod2exp_ct(
    safe_sqisign_ibz_t *r,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
) {
    safe_sqisign_ibz_t tmp;
    uint32_t cexp = exp;
    int out_blen;
    int lout;
    int q;
    uint32_t rem_bits;
    int i;

    if (cexp >= (uint32_t)SAFE_SQISIGN_MAX_BITS) {
        cexp = (uint32_t)(SAFE_SQISIGN_MAX_BITS - 1);
    }
    out_blen = (int)cexp + 1;
    lout = sqi_limbs_for_bits(out_blen);
    q = (int)(cexp >> 6U);
    rem_bits = cexp & 63U;

    safe_sqisign_ibz_copy(&tmp, a);
    safe_sqisign_ibz_set_bound_ct(&tmp, out_blen);
    if (q < lout) {
        tmp.limbs[q] &= safe_pqc_ct_shl64(UINT64_C(1), rem_bits) - UINT64_C(1);
        for (i = q + 1; i < lout; i++) {
            tmp.limbs[i] = UINT64_C(0);
        }
    }
    for (i = lout; i < SAFE_SQISIGN_NLIMBS; i++) {
        tmp.limbs[i] = UINT64_C(0);
    }
    safe_sqisign_ibz_copy(r, &tmp);
    safe_pqc_zeroize(&tmp, sizeof(tmp));
}

/* =========================================================================
 * Block 1: Zero-DIV Constant-Time Division, Modulo, Rounded Division, and
 * Constant-Prime SplitRank Reciprocal Sieve
 * ========================================================================= */

void safe_sqisign_ibz_divmod_ct(
    safe_sqisign_ibz_t *quotient,
    safe_sqisign_ibz_t *remainder,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    uint64_t abs_a[SAFE_SQISIGN_NLIMBS];
    uint64_t abs_b[SAFE_SQISIGN_NLIMBS];
    uint64_t q_u[SAFE_SQISIGN_NLIMBS];
    uint64_t r_u[SAFE_SQISIGN_NLIMBS];
    safe_sqisign_ibz_t q_res;
    safe_sqisign_ibz_t r_res;
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    uint64_t a_neg = ibz_to_abs_limbs(abs_a, la, a);
    uint64_t b_neg = ibz_to_abs_limbs(abs_b, lb, b);

    mp_ct_divmod_unsigned((quotient != NULL) ? q_u : NULL, r_u, abs_a, la, abs_b, lb);

    if (quotient != NULL) {
        safe_sqisign_ibz_init(&q_res);
        mp_copy(q_res.limbs, q_u, la);
        q_res.bitlen = sqi_clamp_bitlen(a->bitlen);
        safe_sqisign_ibz_cneg_ct(&q_res, &q_res, a_neg ^ b_neg);
    }
    if (remainder != NULL) {
        safe_sqisign_ibz_init(&r_res);
        mp_copy(r_res.limbs, r_u, lb);
        r_res.bitlen = sqi_clamp_bitlen(b->bitlen);
        safe_sqisign_ibz_cneg_ct(&r_res, &r_res, a_neg);
    }

    if (quotient != NULL) {
        safe_sqisign_ibz_copy(quotient, &q_res);
        safe_pqc_zeroize(&q_res, sizeof(q_res));
    }
    if (remainder != NULL) {
        safe_sqisign_ibz_copy(remainder, &r_res);
        safe_pqc_zeroize(&r_res, sizeof(r_res));
    }

    safe_pqc_zeroize(abs_a, sizeof(abs_a));
    safe_pqc_zeroize(abs_b, sizeof(abs_b));
    safe_pqc_zeroize(q_u, sizeof(q_u));
    safe_pqc_zeroize(r_u, sizeof(r_u));
}

void safe_sqisign_ibz_floored_divmod_ct(
    safe_sqisign_ibz_t *quotient,
    safe_sqisign_ibz_t *remainder,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t q_tr;
    safe_sqisign_ibz_t r_tr;
    safe_sqisign_ibz_t q_adj;
    safe_sqisign_ibz_t r_adj;
    uint64_t diff_sign = sqi_sign_mask(a) ^ sqi_sign_mask(b);
    uint64_t r_nz;
    uint64_t fix_mask;

    safe_sqisign_ibz_divmod_ct(&q_tr, &r_tr, a, b);
    r_nz = ~mp_is_zero_mask(r_tr.limbs, sqi_limbs_for_bits(r_tr.bitlen));
    fix_mask = SAFE_PQC_BARRIER_U64(diff_sign & r_nz);

    safe_sqisign_ibz_sub_ct(&q_adj, &q_tr, &safe_sqisign_ibz_const_one);
    safe_sqisign_ibz_add_ct(&r_adj, &r_tr, b);

    safe_sqisign_ibz_set_bound_ct(&q_tr, q_adj.bitlen);
    safe_sqisign_ibz_set_bound_ct(&r_tr, r_adj.bitlen);
    mp_cmov(q_tr.limbs, q_adj.limbs, sqi_limbs_for_bits(q_tr.bitlen), fix_mask);
    mp_cmov(r_tr.limbs, r_adj.limbs, sqi_limbs_for_bits(r_tr.bitlen), fix_mask);

    if (quotient != NULL) {
        safe_sqisign_ibz_copy(quotient, &q_tr);
    }
    if (remainder != NULL) {
        safe_sqisign_ibz_copy(remainder, &r_tr);
    }

    safe_pqc_zeroize(&q_tr, sizeof(q_tr));
    safe_pqc_zeroize(&r_tr, sizeof(r_tr));
    safe_pqc_zeroize(&q_adj, sizeof(q_adj));
    safe_pqc_zeroize(&r_adj, sizeof(r_adj));
}

void safe_sqisign_ibz_mod_ct(
    safe_sqisign_ibz_t *r,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    uint64_t abs_a[SAFE_SQISIGN_NLIMBS];
    uint64_t abs_b[SAFE_SQISIGN_NLIMBS];
    uint64_t rem_u[SAFE_SQISIGN_NLIMBS];
    uint64_t sub_u[SAFE_SQISIGN_NLIMBS];
    safe_sqisign_ibz_t res;
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    uint64_t a_neg = ibz_to_abs_limbs(abs_a, la, a);
    uint64_t rem_nz;
    uint64_t fix_mask;

    (void)ibz_to_abs_limbs(abs_b, lb, b);
    mp_ct_divmod_unsigned(NULL, rem_u, abs_a, la, abs_b, lb);

    rem_nz = ~mp_is_zero_mask(rem_u, lb);
    fix_mask = SAFE_PQC_BARRIER_U64(a_neg & rem_nz);
    (void)mp_sub(sub_u, abs_b, rem_u, lb);
    mp_cmov(rem_u, sub_u, lb, fix_mask);

    safe_sqisign_ibz_init(&res);
    mp_copy(res.limbs, rem_u, lb);
    res.bitlen = sqi_clamp_bitlen(b->bitlen);
    safe_sqisign_ibz_copy(r, &res);

    safe_pqc_zeroize(abs_a, sizeof(abs_a));
    safe_pqc_zeroize(abs_b, sizeof(abs_b));
    safe_pqc_zeroize(rem_u, sizeof(rem_u));
    safe_pqc_zeroize(sub_u, sizeof(sub_u));
    safe_pqc_zeroize(&res, sizeof(res));
}

uint64_t safe_sqisign_ibz_mod_u64_ct(const safe_sqisign_ibz_t *n, uint64_t d) {
    uint64_t abs_n[SAFE_SQISIGN_NLIMBS];
    int ln = sqi_limbs_for_bits(n->bitlen);
    uint64_t n_neg = ibz_to_abs_limbs(abs_n, ln, n);
    uint64_t rem = UINT64_C(0);
    uint64_t fix_mask;
    int i;

    for (i = ln - 1; i >= 0; i--) {
        safe_pqc_ct_divmod128by64(rem, abs_n[i], d, NULL, &rem);
    }
    fix_mask = n_neg & ~safe_pqc_ct_is_zero_u64(rem);
    rem = safe_pqc_ct_select_u64(fix_mask, d - rem, rem);
    safe_pqc_zeroize(abs_n, sizeof(abs_n));
    return rem;
}

unsigned long safe_sqisign_ibz_mod_ui_ct(const safe_sqisign_ibz_t *n, unsigned long d) {
    return (unsigned long)safe_sqisign_ibz_mod_u64_ct(n, (uint64_t)d);
}

int safe_sqisign_ibz_divides_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t r;
    int res;
    safe_sqisign_ibz_mod_ct(&r, a, b);
    res = safe_sqisign_ibz_is_zero_ct(&r);
    safe_pqc_zeroize(&r, sizeof(r));
    return res;
}

void safe_sqisign_ibz_rounded_div_ct(
    safe_sqisign_ibz_t *q,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    uint64_t abs_a[SAFE_SQISIGN_NLIMBS];
    uint64_t abs_b[SAFE_SQISIGN_NLIMBS];
    uint64_t q_u[SAFE_SQISIGN_NLIMBS + 1];
    uint64_t r_u[SAFE_SQISIGN_NLIMBS];
    uint64_t two_r[SAFE_SQISIGN_NLIMBS];
    safe_sqisign_ibz_t res;
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    int out_blen = sqi_clamp_bitlen(sqi_int_max(a->bitlen, 2) + 1);
    int lq = sqi_limbs_for_bits(out_blen);
    uint64_t a_neg = ibz_to_abs_limbs(abs_a, la, a);
    uint64_t b_neg = ibz_to_abs_limbs(abs_b, lb, b);
    uint64_t top_carry;
    uint64_t gt_mask;
    uint64_t inc_carry;
    int i;

    mp_zero(q_u, lq);
    mp_ct_divmod_unsigned(q_u, r_u, abs_a, la, abs_b, lb);

    /* Form 2 * |r| and test 2 * |r| > |b| (ties 2 * |r| == |b| round toward 0). */
    top_carry = r_u[lb - 1] >> 63;
    for (i = lb - 1; i > 0; i--) {
        two_r[i] = (r_u[i] << 1) | (r_u[i - 1] >> 63);
    }
    two_r[0] = r_u[0] << 1;

    gt_mask = SAFE_PQC_BARRIER_U64((UINT64_C(0) - top_carry) | mp_lt_unsigned_mask(abs_b, two_r, lb));
    inc_carry = gt_mask & UINT64_C(1);
    for (i = 0; i < lq; i++) {
        q_u[i] = safe_pqc_add64_carry(q_u[i], UINT64_C(0), inc_carry, &inc_carry);
    }

    safe_sqisign_ibz_init(&res);
    mp_copy(res.limbs, q_u, lq);
    res.bitlen = out_blen;
    safe_sqisign_ibz_cneg_ct(&res, &res, a_neg ^ b_neg);
    safe_sqisign_ibz_copy(q, &res);

    safe_pqc_zeroize(abs_a, sizeof(abs_a));
    safe_pqc_zeroize(abs_b, sizeof(abs_b));
    safe_pqc_zeroize(q_u, sizeof(q_u));
    safe_pqc_zeroize(r_u, sizeof(r_u));
    safe_pqc_zeroize(two_r, sizeof(two_r));
    safe_pqc_zeroize(&res, sizeof(res));
}

typedef struct {
    uint32_t d;
    uint32_t shift;
    uint32_t first;
    uint32_t last;
    uint64_t recip64;
} sqi_sieve_batch32_t;

/*
 * Packed 31-bit products of consecutive small primes from safe_sqisign_sieve_primes
 * with certified SplitRank 64-bit floor reciprocals. Reducing an ibz modulo each
 * batch product once amortizes multi-limb reduction across up to 8 primes.
 */
static const sqi_sieve_batch32_t sqi_sieve_batches[52] = {
    { UINT32_C(0x06a61043), 26U,   0U,   8U, UINT64_C(0x9a03f17a1d818899) },
    { UINT32_C(0x037ed0ed), 25U,   8U,  13U, UINT64_C(0x927ab0989b5a0e9b) },
    { UINT32_C(0x23cd611f), 29U,  13U,  18U, UINT64_C(0xe4cff635a5138602) },
    { UINT32_C(0x020691a3), 25U,  18U,  22U, UINT64_C(0xfcc1d52401ecb7b2) },
    { UINT32_C(0x055a60cb), 26U,  22U,  26U, UINT64_C(0xbf4b0e9b1886e129) },
    { UINT32_C(0x09f9f361), 27U,  26U,  30U, UINT64_C(0xcd48fbae9f3939e4) },
    { UINT32_C(0x1627b25d), 28U,  30U,  34U, UINT64_C(0xb8e0f36cb3ef67e1) },
    { UINT32_C(0x2676ed77), 29U,  34U,  38U, UINT64_C(0xd4f9aadeffc4ea5c) },
    { UINT32_C(0x3fcf739d), 29U,  38U,  42U, UINT64_C(0x806162a59aa2d48e) },
    { UINT32_C(0x5f281a99), 30U,  42U,  46U, UINT64_C(0xac2de23372b3a31f) },
    { UINT32_C(0x00b0e211), 23U,  46U,  49U, UINT64_C(0xb94098407001396d) },
    { UINT32_C(0x00ccc817), 23U,  49U,  52U, UINT64_C(0xa003ae1daae42c67) },
    { UINT32_C(0x0102dedd), 24U,  52U,  55U, UINT64_C(0xfd294913d50d05bd) },
    { UINT32_C(0x01341eff), 24U,  55U,  58U, UINT64_C(0xd4b21356bc51e615) },
    { UINT32_C(0x0163888f), 24U,  58U,  61U, UINT64_C(0xb854db306d7e0a02) },
    { UINT32_C(0x01c7ff8d), 24U,  61U,  64U, UINT64_C(0x8fb8482cca57a58e) },
    { UINT32_C(0x021b8e8f), 25U,  64U,  67U, UINT64_C(0xf2ecdeb67412dad0) },
    { UINT32_C(0x028c4daf), 25U,  67U,  70U, UINT64_C(0xc8efe96a52a2576f) },
    { UINT32_C(0x02ede03d), 25U,  70U,  73U, UINT64_C(0xaecaa518b216ff77) },
    { UINT32_C(0x035d9a99), 25U,  73U,  76U, UINT64_C(0x98202693599629f5) },
    { UINT32_C(0x03e18615), 25U,  76U,  79U, UINT64_C(0x83ed27b676a685d3) },
    { UINT32_C(0x04881841), 26U,  79U,  82U, UINT64_C(0xe1f7be8b15f9f567) },
    { UINT32_C(0x0504eb9d), 26U,  82U,  85U, UINT64_C(0xcc04089bd6768a7f) },
    { UINT32_C(0x05a363b5), 26U,  85U,  88U, UINT64_C(0xb59df0a80d754343) },
    { UINT32_C(0x062c59c3), 26U,  88U,  91U, UINT64_C(0xa5e08a76e5f1fbbd) },
    { UINT32_C(0x071cab57), 26U,  91U,  94U, UINT64_C(0x8ffb72831a3c0cef) },
    { UINT32_C(0x07f35ef3), 26U,  94U,  97U, UINT64_C(0x80cb51c7c3def8fb) },
    { UINT32_C(0x0939999d), 27U,  97U, 100U, UINT64_C(0xde0162e398cfc251) },
    { UINT32_C(0x0aa2acff), 27U, 100U, 103U, UINT64_C(0xc09042241a21e718) },
    { UINT32_C(0x0b870189), 27U, 103U, 106U, UINT64_C(0xb1aa065ae9b9f187) },
    { UINT32_C(0x0cb96fef), 27U, 106U, 109U, UINT64_C(0xa0f37922c12f9d6f) },
    { UINT32_C(0x0daf1d73), 27U, 109U, 112U, UINT64_C(0x95a9d29538297b12) },
    { UINT32_C(0x0eec4e3d), 27U, 112U, 115U, UINT64_C(0x893cb858c0ce6a5d) },
    { UINT32_C(0x10313a91), 28U, 115U, 118U, UINT64_C(0xfcf5b1a0ecaa1ac4) },
    { UINT32_C(0x11793cef), 28U, 118U, 121U, UINT64_C(0xea69346563166282) },
    { UINT32_C(0x130b5e75), 28U, 121U, 124U, UINT64_C(0xd7138419142fd885) },
    { UINT32_C(0x154cb85f), 28U, 124U, 127U, UINT64_C(0xc04da401c076c026) },
    { UINT32_C(0x17790271), 28U, 127U, 130U, UINT64_C(0xae8029d5b3238ad3) },
    { UINT32_C(0x192d52bd), 28U, 130U, 133U, UINT64_C(0xa2b0193debb949d3) },
    { UINT32_C(0x1af690dd), 28U, 133U, 136U, UINT64_C(0x97e93a4b538a2004) },
    { UINT32_C(0x1e3edd3f), 28U, 136U, 139U, UINT64_C(0x876cc108d92ce1de) },
    { UINT32_C(0x20a97ea1), 29U, 139U, 142U, UINT64_C(0xfacf877d6812e380) },
    { UINT32_C(0x2248eb29), 29U, 142U, 145U, UINT64_C(0xeef07f094d303ce3) },
    { UINT32_C(0x256db61f), 29U, 145U, 148U, UINT64_C(0xdadecba1e68416a2) },
    { UINT32_C(0x27be57c3), 29U, 148U, 151U, UINT64_C(0xce1f2254e336e82d) },
    { UINT32_C(0x2a578f87), 29U, 151U, 154U, UINT64_C(0xc178d824ab20c8b8) },
    { UINT32_C(0x2e5bc8f9), 29U, 154U, 157U, UINT64_C(0xb0b5aad614c96ee9) },
    { UINT32_C(0x31c4e00f), 29U, 157U, 160U, UINT64_C(0xa499adda47da691b) },
    { UINT32_C(0x3555f625), 29U, 160U, 163U, UINT64_C(0x9997ca7c2cb5732b) },
    { UINT32_C(0x38ba8399), 29U, 163U, 166U, UINT64_C(0x90682e0d5d87b04b) },
    { UINT32_C(0x3cbd7a99), 29U, 166U, 169U, UINT64_C(0x86de9e1c0c59af85) },
    { UINT32_C(0x000fe00f), 19U, 169U, 171U, UINT64_C(0x81018a22d427a86b) }
};

/*
 * Fast SplitRank 64-bit floor-reciprocal step for public divisor d < 2^31
 * where shift in [1, 31] is a public table constant.
 */
static uint32_t sqi_mod_u31_recip64(
    const safe_sqisign_ibz_t *n,
    uint32_t d32,
    uint64_t recip64,
    uint32_t pub_shift
) {
    int ln = sqi_limbs_for_bits(n->bitlen);
    uint64_t rem = UINT64_C(0);
    uint64_t d = (uint64_t)d32;
    int i;

    for (i = ln - 1; i >= 0; i--) {
        uint64_t w = n->limbs[i];
        uint64_t num_hi = (rem << 32) | (w >> 32);
        uint64_t q = safe_pqc_ct_shr64(safe_pqc_mulhi64(num_hi, recip64), pub_shift);
        uint64_t r = num_hi - q * d;
        uint64_t corr = safe_pqc_ct_le_u64(d, r);
        uint64_t num_lo;
        r -= d & corr;

        num_lo = (r << 32) | (w & UINT64_C(0xffffffff));
        q = safe_pqc_ct_shr64(safe_pqc_mulhi64(num_lo, recip64), pub_shift);
        r = num_lo - q * d;
        corr = safe_pqc_ct_le_u64(d, r);
        rem = r - (d & corr);
    }
    return (uint32_t)rem;
}

static uint32_t sqi_recip32_rem_pub(
    uint32_t n,
    uint32_t d,
    uint32_t recip32,
    uint32_t pub_shift
) {
    uint32_t hi = (uint32_t)(((uint64_t)n * (uint64_t)recip32) >> 32);
    uint32_t q = hi >> pub_shift;
    uint32_t r = n - q * d;
    uint32_t corr = safe_pqc_ct_le_u32(d, r);
    return r - (d & corr);
}

uint32_t safe_sqisign_mod_sieve_prime_ct(
    const safe_sqisign_ibz_t *n,
    unsigned prime_index
) {
    unsigned idx = (prime_index < 171U) ? prime_index : 170U;
    const safe_sqisign_prime_recip_t *pr = &safe_sqisign_sieve_primes[idx];
    return sqi_mod_u31_recip64(n, pr->p, pr->recip64, pr->shift);
}

int safe_sqisign_sieve_small_primes_ct(
    const safe_sqisign_ibz_t *n,
    uint32_t sieve_bound
) {
    int ln = sqi_limbs_for_bits(n->bitlen);
    uint64_t upper_or = UINT64_C(0);
    uint32_t composite_mask = UINT32_C(0);
    uint32_t le_one;
    uint32_t is_even;
    uint32_t is_two;
    int li;
    unsigned bi;
    unsigned i;

    for (li = 1; li < ln; li++) {
        upper_or |= n->limbs[li];
    }
    {
        uint32_t single_limb = (uint32_t)safe_pqc_ct_is_zero_u64(upper_or);
        uint64_t w0 = n->limbs[0];
        uint32_t neg = (uint32_t)sqi_sign_mask(n);
        le_one = neg | (single_limb & (uint32_t)safe_pqc_ct_le_u64(w0, UINT64_C(1)));
        is_two = (~neg) & single_limb & (uint32_t)safe_pqc_ct_eq_u64(w0, UINT64_C(2));
        is_even = safe_pqc_ct_is_zero_u32((uint32_t)(w0 & UINT64_C(1))) & ~is_two;

        for (bi = 0U; bi < 52U; bi++) {
            const sqi_sieve_batch32_t *bt = &sqi_sieve_batches[bi];
            uint32_t batch_rem;
            if (safe_sqisign_sieve_primes[bt->first].p > sieve_bound) {
                break;
            }
            batch_rem = sqi_mod_u31_recip64(n, bt->d, bt->recip64, bt->shift);
            for (i = bt->first; i < bt->last; i++) {
                const safe_sqisign_prime_recip_t *pr = &safe_sqisign_sieve_primes[i];
                uint32_t rem;
                uint32_t div_hit;
                uint32_t eq_p;
                if (pr->p > sieve_bound) {
                    break;
                }
                rem = sqi_recip32_rem_pub(batch_rem, pr->p, pr->recip32, pr->shift);
                div_hit = safe_pqc_ct_is_zero_u32(rem);
                eq_p = (~neg) & single_limb & (uint32_t)safe_pqc_ct_eq_u64(w0, (uint64_t)pr->p);
                composite_mask |= div_hit & ~eq_p;
            }
        }
    }

    composite_mask |= le_one | is_even;
    return (int)(safe_pqc_ct_is_zero_u32(composite_mask) & UINT32_C(1));
}

uint32_t safe_sqisign_find_jacobi_minus_one_ct(const safe_sqisign_ibz_t *n) {
    uint32_t selected = UINT32_C(0);
    uint32_t found = UINT32_C(0);
    uint32_t mod8_eq_5 = safe_pqc_ct_eq_u32((uint32_t)(n->limbs[0] & UINT64_C(7)), 5U);
    unsigned bi;
    unsigned i;
    unsigned bit;

    selected = safe_pqc_ct_select_u32(mod8_eq_5, 2U, selected);
    found |= mod8_eq_5;

    /* Batches 0..6 cover indices 0..33 (all 33 odd primes 3..139 + 149). */
    for (bi = 0U; bi < 7U; bi++) {
        const sqi_sieve_batch32_t *bt = &sqi_sieve_batches[bi];
        uint32_t batch_rem = sqi_mod_u31_recip64(n, bt->d, bt->recip64, bt->shift);
        unsigned end_i = (bt->last < 33U) ? bt->last : 33U;

        for (i = bt->first; i < end_i; i++) {
            const safe_sqisign_prime_recip_t *pr = &safe_sqisign_sieve_primes[i];
            uint32_t a = pr->p;
            uint32_t r = sqi_recip32_rem_pub(batch_rem, a, pr->recip32, pr->shift);
            uint32_t r_nz = ~safe_pqc_ct_is_zero_u32(r);
            uint32_t e = (a - 1U) >> 1U;
            uint32_t base = r;
            uint32_t acc = 1U;
            uint32_t is_m1;
            uint32_t take;

            for (bit = 0U; bit < 7U; bit++) {
                uint32_t ebit_mask = UINT32_C(0) - ((e >> bit) & 1U);
                uint32_t prod_rem = sqi_recip32_rem_pub(acc * base, a, pr->recip32, pr->shift);
                acc = safe_pqc_ct_select_u32(ebit_mask, prod_rem, acc);
                base = sqi_recip32_rem_pub(base * base, a, pr->recip32, pr->shift);
            }

            is_m1 = r_nz & safe_pqc_ct_eq_u32(acc, a - 1U);
            take = is_m1 & ~found;
            selected = safe_pqc_ct_select_u32(take, a, selected);
            found |= is_m1;
        }
    }

    return selected;
}

/* =========================================================================
 * Block 2: Constant-Time Predicates, ibz_sqrt_floor_ct, and 4D Lattice Box
 * ========================================================================= */

int safe_sqisign_ibz_cmp_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    int la = sqi_limbs_for_bits(a->bitlen);
    int lb = sqi_limbs_for_bits(b->bitlen);
    int lmax = sqi_int_max(la, lb);
    uint64_t a_hi = sqi_sign_mask(a);
    uint64_t b_hi = sqi_sign_mask(b);
    uint64_t gt = UINT64_C(0);
    uint64_t lt = UINT64_C(0);
    int i;

    for (i = lmax - 1; i >= 0; i--) {
        uint64_t aw = (i < la) ? a->limbs[i] : a_hi;
        uint64_t bw = (i < lb) ? b->limbs[i] : b_hi;
        uint64_t unresolved = ~(gt | lt);
        if (i == lmax - 1) {
            aw ^= UINT64_C(0x8000000000000000);
            bw ^= UINT64_C(0x8000000000000000);
        }
        gt |= unresolved & safe_pqc_ct_lt_u64(bw, aw);
        lt |= unresolved & safe_pqc_ct_lt_u64(aw, bw);
    }
    return (int)(gt & UINT64_C(1)) - (int)(lt & UINT64_C(1));
}

int safe_sqisign_ibz_cmp_int32_ct(const safe_sqisign_ibz_t *x, int32_t y) {
    safe_sqisign_ibz_t yy;
    safe_sqisign_ibz_init(&yy);
    yy.limbs[0] = (uint64_t)(int64_t)y;
    yy.bitlen = 33;
    return safe_sqisign_ibz_cmp_ct(x, &yy);
}

int safe_sqisign_ibz_is_zero_ct(const safe_sqisign_ibz_t *x) {
    uint64_t m = mp_is_zero_mask(x->limbs, sqi_limbs_for_bits(x->bitlen));
    return -(int)(m & UINT64_C(1));
}

int safe_sqisign_ibz_is_one_ct(const safe_sqisign_ibz_t *x) {
    uint64_t m = mp_is_one_mask(x->limbs, sqi_limbs_for_bits(x->bitlen));
    return -(int)(m & UINT64_C(1));
}

int safe_sqisign_ibz_is_positive_ct(const safe_sqisign_ibz_t *x) {
    uint64_t neg = sqi_sign_mask(x);
    return -(int)((~neg) & UINT64_C(1));
}

int safe_sqisign_ibz_is_even_ct(const safe_sqisign_ibz_t *x) {
    uint64_t odd = SAFE_PQC_BARRIER_U64(x->limbs[0] & UINT64_C(1));
    return -(int)(odd ^ UINT64_C(1));
}

int safe_sqisign_ibz_is_odd_ct(const safe_sqisign_ibz_t *x) {
    uint64_t odd = SAFE_PQC_BARRIER_U64(x->limbs[0] & UINT64_C(1));
    return -(int)odd;
}

int safe_sqisign_ibz_bitsize_ct(const safe_sqisign_ibz_t *a) {
    uint64_t abs_a[SAFE_SQISIGN_NLIMBS];
    int la = sqi_limbs_for_bits(a->bitlen);
    int res;
    (void)ibz_to_abs_limbs(abs_a, la, a);
    res = (int)mp_bitsize_ct(abs_a, la);
    safe_pqc_zeroize(abs_a, sizeof(abs_a));
    return res;
}

int safe_sqisign_ibz_two_adic_ct(const safe_sqisign_ibz_t *pow) {
    return (int)mp_two_adic_ct(pow->limbs, sqi_limbs_for_bits(pow->bitlen));
}

void safe_sqisign_ibz_sqrt_floor_ct(
    safe_sqisign_ibz_t *sqrt_out,
    const safe_sqisign_ibz_t *a
) {
    enum { SQI_SQRT_ROOT_LIMBS = (SAFE_SQISIGN_NLIMBS >> 1) + 2 };
    uint64_t root[SQI_SQRT_ROOT_LIMBS];
    uint64_t rem[(SAFE_SQISIGN_NLIMBS >> 1) + 3];
    uint64_t trial[(SAFE_SQISIGN_NLIMBS >> 1) + 3];
    uint64_t diff[(SAFE_SQISIGN_NLIMBS >> 1) + 3];
    int la = sqi_limbs_for_bits(a->bitlen);
    int mag_bits = (a->bitlen > 1) ? (sqi_clamp_bitlen(a->bitlen) - 1) : 0;
    int out_pairs = (mag_bits + 1) >> 1;
    int out_blen = sqi_clamp_bitlen(out_pairs + 1);
    int ls = (la + 1) >> 1;
    int lr;
    uint64_t nonneg_mask = ~sqi_sign_mask(a);
    int li;
    unsigned p;
    int j;

    if (ls < 1) {
        ls = 1;
    } else if (ls > SQI_SQRT_ROOT_LIMBS) {
        ls = SQI_SQRT_ROOT_LIMBS;
    }
    lr = ls + 1;

    mp_zero(root, ls);
    mp_zero(rem, lr);

    for (li = la - 1; li >= 0; li--) {
        uint64_t cur = a->limbs[li] & nonneg_mask;
        for (p = 0U; p < 32U; p++) {
            uint64_t pair = cur >> 62;
            uint64_t borrow = UINT64_C(0);
            uint64_t take;
            uint64_t mask;

            cur <<= 2;

            /* rem = (rem << 2) | pair across lr limbs. */
            for (j = lr - 1; j > 0; j--) {
                rem[j] = (rem[j] << 2) | (rem[j - 1] >> 62);
            }
            rem[0] = (rem[0] << 2) | pair;

            /* trial = (root << 2) | 1 across lr limbs. */
            trial[lr - 1] = root[ls - 1] >> 62;
            for (j = ls - 1; j > 0; j--) {
                trial[j] = (root[j] << 2) | (root[j - 1] >> 62);
            }
            trial[0] = (root[0] << 2) | UINT64_C(1);

            for (j = 0; j < lr; j++) {
                diff[j] = safe_pqc_sub64_borrow(rem[j], trial[j], borrow, &borrow);
            }
            take = borrow ^ UINT64_C(1);
            mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
            for (j = 0; j < lr; j++) {
                rem[j] ^= (rem[j] ^ diff[j]) & mask;
            }
            for (j = ls - 1; j > 0; j--) {
                root[j] = (root[j] << 1) | (root[j - 1] >> 63);
            }
            root[0] = (root[0] << 1) | take;
        }
    }

    safe_sqisign_ibz_init(sqrt_out);
    for (j = 0; j < ls && j < SQI_SQRT_ROOT_LIMBS; j++) {
        sqrt_out->limbs[j] = root[j];
    }
    sqrt_out->bitlen = out_blen;

    safe_pqc_zeroize(root, sizeof(root));
    safe_pqc_zeroize(rem, sizeof(rem));
    safe_pqc_zeroize(trial, sizeof(trial));
    safe_pqc_zeroize(diff, sizeof(diff));
}

int safe_sqisign_quat_bound_box_from_dual_ct(
    safe_sqisign_vec_4_t *box,
    safe_sqisign_mat_4x4_t *u_out,
    const safe_sqisign_ibz_t gram_diag[4],
    const safe_sqisign_mat_4x4_t *ainv,
    const safe_sqisign_ibz_t *lat_m00,
    const safe_sqisign_ibz_t *pinfty_p,
    const safe_sqisign_ibz_t *radius
) {
    safe_sqisign_ibz_t den;
    safe_sqisign_ibz_t num;
    safe_sqisign_ibz_t q;
    safe_sqisign_ibz_t rem;
    uint32_t all_zero = UINT32_MAX;
    int i;
    int j;

    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            safe_sqisign_ibz_copy(&u_out->m[i][j], &ainv->m[j][i]);
        }
    }

    safe_sqisign_ibz_mul_ct(&den, lat_m00, pinfty_p);
    for (i = 0; i < 4; i++) {
        int z;
        safe_sqisign_ibz_mul_ct(&num, &gram_diag[i], radius);
        safe_sqisign_ibz_divmod_ct(&q, &rem, &num, &den);
        safe_sqisign_ibz_sqrt_floor_ct(&box->v[i], &q);
        z = safe_sqisign_ibz_is_zero_ct(&box->v[i]);
        all_zero &= (uint32_t)z;
    }

    safe_pqc_zeroize(&den, sizeof(den));
    safe_pqc_zeroize(&num, sizeof(num));
    safe_pqc_zeroize(&q, sizeof(q));
    safe_pqc_zeroize(&rem, sizeof(rem));
    return (int)((~all_zero) & UINT32_C(1));
}

int safe_sqisign_quat_lattice_bound_parallelogram_ct(
    safe_sqisign_vec_4_t *box,
    safe_sqisign_mat_4x4_t *u_out,
    const safe_sqisign_quat_lattice_t *lat,
    const safe_sqisign_ibz_t *radius,
    const safe_sqisign_quat_alg_t *pinfty,
    safe_sqisign_dual_reduce_fn dual_reduce
) {
    safe_sqisign_quat_lattice_t reduced;
    safe_sqisign_mat_4x4_t ainv;
    safe_sqisign_ibz_t gram_diag[4];
    int i;
    int j;
    int ret;

    safe_sqisign_ibz_init(&reduced.denom);
    for (i = 0; i < 4; i++) {
        safe_sqisign_ibz_init(&gram_diag[i]);
        for (j = 0; j < 4; j++) {
            safe_sqisign_ibz_init(&reduced.basis.m[i][j]);
            safe_sqisign_ibz_init(&ainv.m[i][j]);
        }
    }

    dual_reduce(&reduced, gram_diag, &ainv, lat, pinfty);
    ret = safe_sqisign_quat_bound_box_from_dual_ct(
        box,
        u_out,
        gram_diag,
        &ainv,
        &lat->basis.m[0][0],
        &pinfty->p,
        radius
    );

    safe_pqc_zeroize(&reduced, sizeof(reduced));
    safe_pqc_zeroize(&ainv, sizeof(ainv));
    safe_pqc_zeroize(gram_diag, sizeof(gram_diag));
    return ret;
}

/* =========================================================================
 * Block 3: 62-Step Batched Bernstein-Yang GCD, Minimal-Bezout XGCD, InvMod,
 * Hensel InvMod2e, CRT, and Constant-Time Binary Jacobi/Legendre
 * ========================================================================= */

typedef struct {
    int64_t u;
    int64_t v;
    int64_t q;
    int64_t r;
} sqi_by62_mat_t;

/* Exact floor((49 * m + 80) / 17) without division instructions even at -O0. */
static int sqi_by_total_iters(int m_bits) {
    uint64_t num = (uint64_t)(49U * (unsigned)m_bits + 80U);
    return (int)((num * UINT64_C(0xf0f0f0f1)) >> 36);
}

/* 5-step Newton-Hensel 2-adic inverse of an odd 64-bit word modulo 2^64. */
static uint64_t sqi_inv64_odd(uint64_t a) {
    uint64_t x = a;
    x *= UINT64_C(2) - a * x;
    x *= UINT64_C(2) - a * x;
    x *= UINT64_C(2) - a * x;
    x *= UINT64_C(2) - a * x;
    x *= UINT64_C(2) - a * x;
    return x;
}

/*
 * Executes steps (1 <= steps <= 62) scalar Bernstein-Yang divsteps in registers
 * on the low 64-bit words (f0, g0) with f0 odd, updating *delta_io and writing
 * the exact transition matrix M = [[u, v], [q, r]] satisfying |u|+|v| <= 2^62,
 * |q|+|r| <= 2^62, and 2^steps * [f_new; g_new] = M * [f; g].
 */
static void sqi_divsteps_62(
    int32_t *delta_io,
    uint64_t f0,
    uint64_t g0,
    unsigned steps,
    sqi_by62_mat_t *mat_out
) {
    int32_t delta = *delta_io;
    uint64_t u = UINT64_C(1);
    uint64_t v = UINT64_C(0);
    uint64_t q = UINT64_C(0);
    uint64_t r = UINT64_C(1);
    unsigned t;

    for (t = 0U; t < steps; t++) {
        uint64_t g_odd = g0 & UINT64_C(1);
        uint32_t gt0 = safe_pqc_ct_lt_i32(0, delta);
        uint64_t swap_m = safe_pqc_ct_mask64_from_u32((uint32_t)g_odd & gt0);
        uint64_t odd_m = SAFE_PQC_BARRIER_U64(UINT64_C(0) - g_odd);
        uint64_t f_old = f0;
        uint64_t g_old = g0;
        uint64_t u_old = u;
        uint64_t v_old = v;
        uint64_t q_old = q;
        uint64_t r_old = r;
        uint64_t f_add;
        uint64_t u_add;
        uint64_t v_add;

        delta = (int32_t)safe_pqc_ct_select_u32(
            (uint32_t)swap_m,
            (uint32_t)(1 - delta),
            (uint32_t)(1 + delta)
        );

        /* f_new = swap ? g_old : f_old; g_new = (g_old + (swap ? -f_old : (odd ? f_old : 0))) >> 1. */
        f0 = safe_pqc_ct_select_u64(swap_m, g_old, f_old);
        f_add = ((f_old & odd_m) ^ swap_m) + (swap_m & UINT64_C(1));
        g0 = (g_old + f_add) >> 1;

        u_add = ((u_old & odd_m) ^ swap_m) + (swap_m & UINT64_C(1));
        v_add = ((v_old & odd_m) ^ swap_m) + (swap_m & UINT64_C(1));
        u = safe_pqc_ct_select_u64(swap_m, q_old, u_old) << 1;
        v = safe_pqc_ct_select_u64(swap_m, r_old, v_old) << 1;
        q = q_old + u_add;
        r = r_old + v_add;
    }

    *delta_io = delta;
    mat_out->u = (int64_t)u;
    mat_out->v = (int64_t)v;
    mat_out->q = (int64_t)q;
    mat_out->r = (int64_t)r;
}

/* Signed len-limb linear combination out = c1 * a + c2 * b (UBSan-clean). */
static void sqi_lincomb_signed(
    uint64_t *out,
    int len,
    int64_t c1,
    const uint64_t *a,
    int64_t c2,
    const uint64_t *b
) {
    uint64_t abs_a[SQI_WIDE_LIMBS];
    uint64_t abs_b[SQI_WIDE_LIMBS];
    uint64_t p1[SQI_WIDE_LIMBS];
    uint64_t p2[SQI_WIDE_LIMBS];
    uint64_t sc1 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((uint64_t)c1 >> 63));
    uint64_t sc2 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((uint64_t)c2 >> 63));
    uint64_t mc1 = ((uint64_t)c1 ^ sc1) + (sc1 & UINT64_C(1));
    uint64_t mc2 = ((uint64_t)c2 ^ sc2) + (sc2 & UINT64_C(1));
    uint64_t sa = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (a[len - 1] >> 63));
    uint64_t sb = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (b[len - 1] >> 63));

    mp_cneg(abs_a, a, len, sa);
    mp_cneg(abs_b, b, len, sb);

    mp_mul_unsigned_ct(p1, len, abs_a, len, &mc1, 1);
    mp_mul_unsigned_ct(p2, len, abs_b, len, &mc2, 1);
    mp_cneg(p1, p1, len, sc1 ^ sa);
    mp_cneg(p2, p2, len, sc2 ^ sb);
    (void)mp_add(out, p1, p2, len);

    safe_pqc_zeroize(abs_a, sizeof(abs_a));
    safe_pqc_zeroize(abs_b, sizeof(abs_b));
    safe_pqc_zeroize(p1, sizeof(p1));
    safe_pqc_zeroize(p2, sizeof(p2));
}

static void sqi_by_update_fg(
    uint64_t *f,
    uint64_t *g,
    int l_fg,
    const sqi_by62_mat_t *mat,
    unsigned steps
) {
    uint64_t nf[SQI_WIDE_LIMBS];
    uint64_t ng[SQI_WIDE_LIMBS];

    sqi_lincomb_signed(nf, l_fg, mat->u, f, mat->v, g);
    sqi_lincomb_signed(ng, l_fg, mat->q, f, mat->r, g);
    mp_asr_public_small(nf, l_fg, steps);
    mp_asr_public_small(ng, l_fg, steps);
    mp_copy(f, nf, l_fg);
    mp_copy(g, ng, l_fg);

    safe_pqc_zeroize(nf, sizeof(nf));
    safe_pqc_zeroize(ng, sizeof(ng));
}

static void sqi_mont_shr_mod_odd(
    uint64_t *x,
    int l_de,
    const uint64_t *mod_ext,
    uint64_t neg_m_inv64,
    unsigned steps
) {
    uint64_t km_prod[SQI_WIDE_LIMBS];
    uint64_t diff[SQI_WIDE_LIMBS];
    uint64_t mask_s = (UINT64_C(1) << steps) - UINT64_C(1);
    uint64_t k_mont = (x[0] * neg_m_inv64) & mask_s;
    uint64_t x_nonneg;
    uint64_t ge_mod;

    mp_mul_unsigned_ct(km_prod, l_de, mod_ext, l_de, &k_mont, 1);
    (void)mp_add(x, x, km_prod, l_de);
    mp_asr_public_small(x, l_de, steps);

    /* Result lies in [-M, 2*M); subtract M once if non-negative and >= M. */
    x_nonneg = ~SAFE_PQC_BARRIER_U64(UINT64_C(0) - (x[l_de - 1] >> 63));
    (void)mp_sub(diff, x, mod_ext, l_de);
    ge_mod = x_nonneg & ~SAFE_PQC_BARRIER_U64(UINT64_C(0) - (diff[l_de - 1] >> 63));
    mp_cmov(x, diff, l_de, ge_mod);

    safe_pqc_zeroize(km_prod, sizeof(km_prod));
    safe_pqc_zeroize(diff, sizeof(diff));
}

static void sqi_by_update_de_mod(
    uint64_t *d,
    uint64_t *e,
    int l_de,
    const sqi_by62_mat_t *mat,
    const uint64_t *mod_ext,
    uint64_t neg_m_inv64,
    unsigned steps
) {
    uint64_t nd[SQI_WIDE_LIMBS];
    uint64_t ne[SQI_WIDE_LIMBS];

    sqi_lincomb_signed(nd, l_de, mat->u, d, mat->v, e);
    sqi_lincomb_signed(ne, l_de, mat->q, d, mat->r, e);
    sqi_mont_shr_mod_odd(nd, l_de, mod_ext, neg_m_inv64, steps);
    sqi_mont_shr_mod_odd(ne, l_de, mod_ext, neg_m_inv64, steps);
    mp_copy(d, nd, l_de);
    mp_copy(e, ne, l_de);

    safe_pqc_zeroize(nd, sizeof(nd));
    safe_pqc_zeroize(ne, sizeof(ne));
}

void safe_sqisign_ibz_gcd_ct(
    safe_sqisign_ibz_t *gcd,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    uint64_t f[SAFE_SQISIGN_NLIMBS + 2];
    uint64_t g[SAFE_SQISIGN_NLIMBS + 2];
    uint64_t or_ab[SAFE_SQISIGN_NLIMBS];
    safe_sqisign_ibz_t res;
    int n_bits = sqi_clamp_bitlen(sqi_int_max(a->bitlen, b->bitlen));
    int l = sqi_limbs_for_bits(n_bits);
    int l_fg = l + 1;
    uint64_t both_zero;
    uint64_t f_even;
    unsigned k_shift;
    int total_iters;
    int done;
    int32_t delta = 1;
    int i;

    mp_zero(f, l_fg);
    mp_zero(g, l_fg);
    mp_zero(or_ab, SAFE_SQISIGN_NLIMBS);
    (void)ibz_to_abs_limbs(f, l, a);
    (void)ibz_to_abs_limbs(g, l, b);

    for (i = 0; i < l; i++) {
        or_ab[i] = f[i] | g[i];
    }
    both_zero = mp_is_zero_mask(or_ab, l);
    k_shift = mp_two_adic_ct(or_ab, l);
    mp_ct_shr_bits(f, l, (uint32_t)k_shift);
    mp_ct_shr_bits(g, l, (uint32_t)k_shift);

    /* Ensure f is the odd operand (or dummy 1 when both inputs are 0). */
    f_even = safe_pqc_ct_is_zero_u64(f[0] & UINT64_C(1));
    mp_cswap(f, g, l, f_even);
    f[0] = safe_pqc_ct_select_u64(both_zero, UINT64_C(1), f[0]);

    total_iters = sqi_by_total_iters(n_bits);
    for (done = 0; done < total_iters; done += 62) {
        unsigned steps = (done + 62 <= total_iters) ? 62U : (unsigned)(total_iters - done);
        sqi_by62_mat_t mat;
        sqi_divsteps_62(&delta, f[0], g[0], steps, &mat);
        sqi_by_update_fg(f, g, l_fg, &mat, steps);
        safe_pqc_zeroize(&mat, sizeof(mat));
    }

    /* Take |f|, restore factor 2^k, and zero when gcd(0, 0) = 0. */
    mp_cneg(f, f, l_fg, SAFE_PQC_BARRIER_U64(UINT64_C(0) - (f[l_fg - 1] >> 63)));
    mp_ct_shl_bits(f, l, (uint32_t)k_shift);
    for (i = 0; i < l; i++) {
        f[i] &= ~both_zero;
    }

    safe_sqisign_ibz_init(&res);
    mp_copy(res.limbs, f, l);
    res.bitlen = (int)safe_pqc_ct_select_u32((uint32_t)both_zero, 1U, (uint32_t)n_bits);
    safe_sqisign_ibz_copy(gcd, &res);

    safe_pqc_zeroize(f, sizeof(f));
    safe_pqc_zeroize(g, sizeof(g));
    safe_pqc_zeroize(or_ab, sizeof(or_ab));
    safe_pqc_zeroize(&res, sizeof(res));
}

/* Odd-modulus modular inverse inv = a_nonneg^-1 mod m_odd (m_odd >= 3 odd). */
static uint64_t sqi_invmod_odd_limbs_ct(
    uint64_t *inv_out,
    const uint64_t *a_mod,
    const uint64_t *m_odd,
    int l,
    int m_bits
) {
    uint64_t f[SAFE_SQISIGN_NLIMBS + 2];
    uint64_t g[SAFE_SQISIGN_NLIMBS + 2];
    uint64_t d[SAFE_SQISIGN_NLIMBS + 3];
    uint64_t e[SAFE_SQISIGN_NLIMBS + 3];
    uint64_t mod_ext[SAFE_SQISIGN_NLIMBS + 3];
    uint64_t tmp[SAFE_SQISIGN_NLIMBS + 3];
    int l_fg = l + 1;
    int l_de = l + 2;
    uint64_t neg_m_inv64 = UINT64_C(0) - sqi_inv64_odd(m_odd[0] | UINT64_C(1));
    int total_iters = sqi_by_total_iters(m_bits);
    int32_t delta = 1;
    int done;
    uint64_t f_neg;
    uint64_t d_neg;
    uint64_t exists_mask;

    mp_zero(f, l_fg);
    mp_zero(g, l_fg);
    mp_zero(d, l_de);
    mp_zero(e, l_de);
    mp_zero(mod_ext, l_de);

    mp_copy(f, m_odd, l);
    mp_copy(g, a_mod, l);
    mp_copy(mod_ext, m_odd, l);
    e[0] = UINT64_C(1);

    for (done = 0; done < total_iters; done += 62) {
        unsigned steps = (done + 62 <= total_iters) ? 62U : (unsigned)(total_iters - done);
        sqi_by62_mat_t mat;
        sqi_divsteps_62(&delta, f[0], g[0], steps, &mat);
        sqi_by_update_fg(f, g, l_fg, &mat, steps);
        sqi_by_update_de_mod(d, e, l_de, &mat, mod_ext, neg_m_inv64, steps);
        safe_pqc_zeroize(&mat, sizeof(mat));
    }

    f_neg = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (f[l_fg - 1] >> 63));
    mp_cneg(f, f, l_fg, f_neg);
    mp_cneg(d, d, l_de, f_neg);

    /* Normalize d from (-M, M] into [0, M). */
    d_neg = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (d[l_de - 1] >> 63));
    (void)mp_add(tmp, d, mod_ext, l_de);
    mp_cmov(d, tmp, l_de, d_neg);
    {
        uint64_t eq_m = mp_eq_mask(d, mod_ext, l_de);
        int i;
        for (i = 0; i < l; i++) {
            inv_out[i] = d[i] & ~eq_m;
        }
    }

    exists_mask = mp_is_one_mask(f, l_fg);

    safe_pqc_zeroize(f, sizeof(f));
    safe_pqc_zeroize(g, sizeof(g));
    safe_pqc_zeroize(d, sizeof(d));
    safe_pqc_zeroize(e, sizeof(e));
    safe_pqc_zeroize(mod_ext, sizeof(mod_ext));
    safe_pqc_zeroize(tmp, sizeof(tmp));
    return exists_mask;
}

int safe_sqisign_ibz_invmod_2e_ct(
    safe_sqisign_ibz_t *inv,
    const safe_sqisign_ibz_t *a,
    int e
) {
    safe_sqisign_ibz_t x;
    safe_sqisign_ibz_t a_red;
    safe_sqisign_ibz_t t;
    int exists;
    int prec;

    if (e <= 0) {
        safe_sqisign_ibz_init(inv);
        return -1;
    }

    exists = safe_sqisign_ibz_is_odd_ct(a);
    safe_sqisign_ibz_init(&x);
    x.limbs[0] = sqi_inv64_odd(a->limbs[0] | UINT64_C(1));
    x.bitlen = sqi_clamp_bitlen((e < 64) ? (e + 1) : 65);
    safe_sqisign_ibz_mod2exp_ct(&x, &x, (uint32_t)sqi_int_min(e, 64));

    prec = 64;
    while (prec < e) {
        int next = (prec <= (e >> 1)) ? (prec << 1) : e;
        safe_sqisign_ibz_mod2exp_ct(&a_red, a, (uint32_t)next);
        safe_sqisign_ibz_mul_ct(&t, &a_red, &x);
        safe_sqisign_ibz_mod2exp_ct(&t, &t, (uint32_t)next);
        safe_sqisign_ibz_sub_ct(&t, &safe_sqisign_ibz_const_two, &t);
        safe_sqisign_ibz_mul_ct(&x, &x, &t);
        safe_sqisign_ibz_mod2exp_ct(&x, &x, (uint32_t)next);
        prec = next;
    }

    safe_sqisign_ibz_mod2exp_ct(inv, &x, (uint32_t)e);
    safe_pqc_zeroize(&x, sizeof(x));
    safe_pqc_zeroize(&a_red, sizeof(a_red));
    safe_pqc_zeroize(&t, sizeof(t));
    return exists;
}

int safe_sqisign_ibz_invmat_2e_ct(
    safe_sqisign_ibz_t *r1,
    safe_sqisign_ibz_t *r2,
    safe_sqisign_ibz_t *s1,
    safe_sqisign_ibz_t *s2,
    int e
) {
    safe_sqisign_ibz_t a;
    safe_sqisign_ibz_t b;
    safe_sqisign_ibz_t c;
    safe_sqisign_ibz_t d;
    safe_sqisign_ibz_t det;
    safe_sqisign_ibz_t tmp;
    safe_sqisign_ibz_t neg;
    int exists;

    safe_sqisign_ibz_mod2exp_ct(&a, r1, (uint32_t)e);
    safe_sqisign_ibz_mod2exp_ct(&b, r2, (uint32_t)e);
    safe_sqisign_ibz_mod2exp_ct(&c, s1, (uint32_t)e);
    safe_sqisign_ibz_mod2exp_ct(&d, s2, (uint32_t)e);

    safe_sqisign_ibz_mul_ct(&det, &a, &d);
    safe_sqisign_ibz_mul_ct(&tmp, &b, &c);
    safe_sqisign_ibz_sub_ct(&det, &det, &tmp);
    safe_sqisign_ibz_mod2exp_ct(&det, &det, (uint32_t)e);

    exists = safe_sqisign_ibz_invmod_2e_ct(&det, &det, e);

    safe_sqisign_ibz_mul_ct(&tmp, &d, &det);
    safe_sqisign_ibz_mod2exp_ct(r1, &tmp, (uint32_t)e);

    safe_sqisign_ibz_neg_ct(&neg, &b);
    safe_sqisign_ibz_mul_ct(&tmp, &neg, &det);
    safe_sqisign_ibz_mod2exp_ct(r2, &tmp, (uint32_t)e);

    safe_sqisign_ibz_neg_ct(&neg, &c);
    safe_sqisign_ibz_mul_ct(&tmp, &neg, &det);
    safe_sqisign_ibz_mod2exp_ct(s1, &tmp, (uint32_t)e);

    safe_sqisign_ibz_mul_ct(&tmp, &a, &det);
    safe_sqisign_ibz_mod2exp_ct(s2, &tmp, (uint32_t)e);

    safe_pqc_zeroize(&a, sizeof(a));
    safe_pqc_zeroize(&b, sizeof(b));
    safe_pqc_zeroize(&c, sizeof(c));
    safe_pqc_zeroize(&d, sizeof(d));
    safe_pqc_zeroize(&det, sizeof(det));
    safe_pqc_zeroize(&tmp, sizeof(tmp));
    safe_pqc_zeroize(&neg, sizeof(neg));
    return exists;
}

/*
 * General constant-time modular inverse for any positive modulus mod = 2^k * M_odd
 * (odd, power-of-two, or mixed even composite), uniting 62-step Bernstein-Yang
 * divsteps modulo M_odd with Hensel lifting modulo 2^k via Garner CRT.
 */
int safe_sqisign_ibz_invmod_ct(
    safe_sqisign_ibz_t *inv,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *mod
) {
    safe_sqisign_ibz_t mod_work;
    safe_sqisign_ibz_t a_red;
    safe_sqisign_ibz_t m_odd_ibz;
    safe_sqisign_ibz_t a_mod_odd;
    safe_sqisign_ibz_t inv_odd_ibz;
    safe_sqisign_ibz_t res;
    int raw_m_bits = sqi_clamp_bitlen(mod->bitlen);
    int raw_l = sqi_limbs_for_bits(raw_m_bits);
    uint64_t mod_neg = sqi_sign_mask(mod);
    uint64_t mod_zero = mp_is_zero_mask(mod->limbs, raw_l);
    uint64_t mod_le_zero = mod_neg | mod_zero;
    uint64_t mod_is_one = (~mod_neg) & mp_is_one_mask(mod->limbs, raw_l);
    uint64_t use_dummy_mod = mod_le_zero | mod_is_one;
    int m_bits = (int)safe_pqc_ct_select_u32(
        safe_pqc_ct_lt_u32((uint32_t)raw_m_bits, 3U),
        3U,
        (uint32_t)raw_m_bits
    );
    int l = sqi_limbs_for_bits(m_bits);
    unsigned k;
    uint64_t has_2k;
    uint64_t m_odd_is_one;
    uint64_t exists_odd;
    uint64_t exists_2k;
    uint64_t exists_mask;

    safe_sqisign_ibz_copy(&mod_work, mod);
    mp_cmov(mod_work.limbs, safe_sqisign_ibz_const_three.limbs, SAFE_SQISIGN_NLIMBS, use_dummy_mod);
    mod_work.bitlen = m_bits;

    k = mp_two_adic_ct(mod_work.limbs, l);
    has_2k = ~safe_pqc_ct_is_zero_u64((uint64_t)k);

    safe_sqisign_ibz_mod_ct(&a_red, a, &mod_work);

    safe_sqisign_ibz_copy(&m_odd_ibz, &mod_work);
    mp_ct_shr_bits(m_odd_ibz.limbs, l, (uint32_t)k);
    m_odd_is_one = mp_is_one_mask(m_odd_ibz.limbs, l);

    /* Odd component M_odd (use safe dummy modulus 3 when M_odd == 1). */
    {
        safe_sqisign_ibz_t safe_m_odd;
        safe_sqisign_ibz_copy(&safe_m_odd, &m_odd_ibz);
        safe_m_odd.limbs[0] = safe_pqc_ct_select_u64(m_odd_is_one, UINT64_C(3), safe_m_odd.limbs[0]);
        safe_sqisign_ibz_mod_ct(&a_mod_odd, &a_red, &safe_m_odd);

        safe_sqisign_ibz_init(&inv_odd_ibz);
        inv_odd_ibz.bitlen = m_bits;
        exists_odd = sqi_invmod_odd_limbs_ct(
            inv_odd_ibz.limbs,
            a_mod_odd.limbs,
            safe_m_odd.limbs,
            l,
            m_bits
        );
        exists_odd = safe_pqc_ct_select_u64(m_odd_is_one, UINT64_MAX, exists_odd);
        mp_cmov(inv_odd_ibz.limbs, safe_sqisign_ibz_const_zero.limbs, l, m_odd_is_one);
        safe_pqc_zeroize(&safe_m_odd, sizeof(safe_m_odd));
    }

    /* Power-of-two component 2^k and Garner combination when k > 0. */
    exists_2k = safe_pqc_ct_select_u64(
        has_2k,
        SAFE_PQC_BARRIER_U64(UINT64_C(0) - (a_red.limbs[0] & UINT64_C(1))),
        UINT64_MAX
    );

    safe_sqisign_ibz_copy(&res, &inv_odd_ibz);
    {
        safe_sqisign_ibz_t inv_2k;
        safe_sqisign_ibz_t m_inv_2k;
        safe_sqisign_ibz_t h;
        safe_sqisign_ibz_t prod;
        int max_e = (m_bits > 1) ? (m_bits - 1) : 1;
        int i;

        (void)safe_sqisign_ibz_invmod_2e_ct(&inv_2k, &a_red, max_e);
        (void)safe_sqisign_ibz_invmod_2e_ct(&m_inv_2k, &m_odd_ibz, max_e);
        safe_sqisign_ibz_sub_ct(&h, &inv_2k, &inv_odd_ibz);
        safe_sqisign_ibz_mul_ct(&h, &h, &m_inv_2k);

        /* Constant-time mask of h to low k bits (yields h = 0 when k == 0). */
        for (i = 0; i < SAFE_SQISIGN_NLIMBS; i++) {
            uint32_t limb_base = (uint32_t)i * 64U;
            uint32_t full = safe_pqc_ct_le_u32(limb_base + 64U, (uint32_t)k);
            uint32_t part = safe_pqc_ct_lt_u32(limb_base, (uint32_t)k) & ~full;
            uint32_t rem_k = ((uint32_t)k - limb_base) & 63U;
            uint64_t pmask = safe_pqc_ct_shl64(UINT64_C(1), rem_k) - UINT64_C(1);
            uint64_t wmask = safe_pqc_ct_select_u64(
                safe_pqc_ct_mask64_from_u32(full),
                UINT64_MAX,
                safe_pqc_ct_select_u64(safe_pqc_ct_mask64_from_u32(part), pmask, UINT64_C(0))
            );
            h.limbs[i] &= wmask & has_2k;
        }
        h.bitlen = m_bits;

        safe_sqisign_ibz_mul_ct(&prod, &m_odd_ibz, &h);
        safe_sqisign_ibz_add_ct(&res, &inv_odd_ibz, &prod);
        safe_sqisign_ibz_set_bound_ct(&res, m_bits);

        safe_pqc_zeroize(&inv_2k, sizeof(inv_2k));
        safe_pqc_zeroize(&m_inv_2k, sizeof(m_inv_2k));
        safe_pqc_zeroize(&h, sizeof(h));
        safe_pqc_zeroize(&prod, sizeof(prod));
    }

    exists_mask = exists_odd & exists_2k;
    exists_mask = safe_pqc_ct_select_u64(mod_is_one, UINT64_MAX, exists_mask) & ~mod_le_zero;
    mp_cmov(res.limbs, safe_sqisign_ibz_const_zero.limbs, SAFE_SQISIGN_NLIMBS, use_dummy_mod | ~exists_mask);
    res.bitlen = raw_m_bits;
    safe_sqisign_ibz_copy(inv, &res);

    safe_pqc_zeroize(&mod_work, sizeof(mod_work));
    safe_pqc_zeroize(&a_red, sizeof(a_red));
    safe_pqc_zeroize(&m_odd_ibz, sizeof(m_odd_ibz));
    safe_pqc_zeroize(&a_mod_odd, sizeof(a_mod_odd));
    safe_pqc_zeroize(&inv_odd_ibz, sizeof(inv_odd_ibz));
    safe_pqc_zeroize(&res, sizeof(res));
    return -(int)(exists_mask & UINT64_C(1));
}

void safe_sqisign_ibz_xgcd_ct(
    safe_sqisign_ibz_t *gcd,
    safe_sqisign_ibz_t *u,
    safe_sqisign_ibz_t *v,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t a_in;
    safe_sqisign_ibz_t b_in;
    safe_sqisign_ibz_t abs_a;
    safe_sqisign_ibz_t abs_b;
    safe_sqisign_ibz_t g_val;
    safe_sqisign_ibz_t g_safe;
    safe_sqisign_ibz_t a_cop;
    safe_sqisign_ibz_t b_cop;
    safe_sqisign_ibz_t b_safe;
    safe_sqisign_ibz_t rem_ign;
    safe_sqisign_ibz_t u0;
    safe_sqisign_ibz_t two_u0;
    safe_sqisign_ibz_t u0_sub;
    safe_sqisign_ibz_t u_min;
    safe_sqisign_ibz_t v_min;
    safe_sqisign_ibz_t u_out;
    safe_sqisign_ibz_t v_out;
    int n_bits;
    uint64_t a_neg;
    uint64_t b_neg;
    uint64_t a_zero;
    uint64_t b_zero;
    uint64_t gt_half;

    safe_sqisign_ibz_copy(&a_in, a);
    safe_sqisign_ibz_copy(&b_in, b);
    n_bits = sqi_clamp_bitlen(sqi_int_max(a_in.bitlen, b_in.bitlen) + 2);

    a_neg = sqi_sign_mask(&a_in);
    b_neg = sqi_sign_mask(&b_in);
    safe_sqisign_ibz_cneg_ct(&abs_a, &a_in, a_neg);
    safe_sqisign_ibz_cneg_ct(&abs_b, &b_in, b_neg);

    a_zero = mp_is_zero_mask(abs_a.limbs, sqi_limbs_for_bits(abs_a.bitlen));
    b_zero = mp_is_zero_mask(abs_b.limbs, sqi_limbs_for_bits(abs_b.bitlen));

    safe_sqisign_ibz_gcd_ct(&g_val, &abs_a, &abs_b);

    /* Guard g_safe >= 1 when a == 0 && b == 0. */
    safe_sqisign_ibz_copy(&g_safe, &g_val);
    g_safe.limbs[0] = safe_pqc_ct_select_u64(a_zero & b_zero, UINT64_C(1), g_safe.limbs[0]);

    safe_sqisign_ibz_divmod_ct(&a_cop, &rem_ign, &abs_a, &g_safe);
    safe_sqisign_ibz_divmod_ct(&b_cop, &rem_ign, &abs_b, &g_safe);

    /* Guard b_safe >= 1 when b == 0. */
    safe_sqisign_ibz_copy(&b_safe, &b_cop);
    b_safe.limbs[0] = safe_pqc_ct_select_u64(b_zero, UINT64_C(1), b_safe.limbs[0]);
    if (b_safe.bitlen < 2) {
        b_safe.bitlen = 2;
    }

    (void)safe_sqisign_ibz_invmod_ct(&u0, &a_cop, &b_safe);
    safe_sqisign_ibz_add_ct(&two_u0, &u0, &u0);
    gt_half = safe_pqc_ct_mask64_from_u32(
        safe_pqc_ct_lt_i32(0, (int32_t)safe_sqisign_ibz_cmp_ct(&two_u0, &b_safe))
    );
    safe_sqisign_ibz_sub_ct(&u0_sub, &u0, &b_safe);

    safe_sqisign_ibz_copy(&u_min, &u0);
    safe_sqisign_ibz_set_bound_ct(&u_min, n_bits);
    safe_sqisign_ibz_set_bound_ct(&u0_sub, n_bits);
    mp_cmov(u_min.limbs, u0_sub.limbs, sqi_limbs_for_bits(n_bits), gt_half);

    /*
     * Compute v_min = (1 - u_min * a_cop) / b_safe in double-width limbs so
     * full-width inputs never overflow intermediate products.
     */
    {
        uint64_t u_abs[SAFE_SQISIGN_NLIMBS];
        uint64_t prod_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t num_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t q_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t r_w[SAFE_SQISIGN_NLIMBS + 1];
        uint64_t b_w[SAFE_SQISIGN_NLIMBS + 1];
        uint64_t u_neg = ibz_to_abs_limbs(u_abs, sqi_limbs_for_bits(u_min.bitlen), &u_min);
        int lu = sqi_limbs_for_bits(u_min.bitlen);
        int la_c = sqi_limbs_for_bits(a_cop.bitlen);
        int lb_c = sqi_limbs_for_bits(b_safe.bitlen);
        int lw = lu + la_c;
        uint64_t num_neg;
        uint64_t one_arr[2 * SAFE_SQISIGN_NLIMBS + 2];

        mp_zero(one_arr, lw);
        one_arr[0] = UINT64_C(1);
        mp_mul_unsigned_ct(prod_w, lw, u_abs, lu, a_cop.limbs, la_c);

        /*
         * If u_min >= 0: 1 - |u_min|*a_cop = -( |u_min|*a_cop - 1 ) when |u_min|*a_cop >= 1,
         * or +1 when u_min == 0. If u_min < 0: 1 + |u_min|*a_cop > 0.
         */
        {
            uint64_t u_is_z = mp_is_zero_mask(u_abs, lu);
            uint64_t sum_pos[2 * SAFE_SQISIGN_NLIMBS + 2];
            uint64_t diff_neg[2 * SAFE_SQISIGN_NLIMBS + 2];
            (void)mp_add(sum_pos, prod_w, one_arr, lw);
            (void)mp_sub(diff_neg, prod_w, one_arr, lw);
            mp_copy(num_w, diff_neg, lw);
            mp_cmov(num_w, one_arr, lw, u_is_z);
            mp_cmov(num_w, sum_pos, lw, u_neg);
            num_neg = (~u_neg) & (~u_is_z);
            safe_pqc_zeroize(sum_pos, sizeof(sum_pos));
            safe_pqc_zeroize(diff_neg, sizeof(diff_neg));
        }

        mp_copy(b_w, b_safe.limbs, lb_c);
        mp_ct_divmod_unsigned(q_w, r_w, num_w, lw, b_w, lb_c);

        safe_sqisign_ibz_init(&v_min);
        mp_copy(v_min.limbs, q_w, sqi_limbs_for_bits(n_bits));
        v_min.bitlen = n_bits;
        safe_sqisign_ibz_cneg_ct(&v_min, &v_min, num_neg);

        safe_pqc_zeroize(u_abs, sizeof(u_abs));
        safe_pqc_zeroize(prod_w, sizeof(prod_w));
        safe_pqc_zeroize(num_w, sizeof(num_w));
        safe_pqc_zeroize(q_w, sizeof(q_w));
        safe_pqc_zeroize(r_w, sizeof(r_w));
        safe_pqc_zeroize(b_w, sizeof(b_w));
    }

    safe_sqisign_ibz_cneg_ct(&u_out, &u_min, a_neg);
    safe_sqisign_ibz_cneg_ct(&v_out, &v_min, b_neg);

    /* Special cases: b == 0 -> (u = sgn(a) or +1 when a==0, v = 0); a == 0 && b != 0 -> (u = 0, v = sgn(b)). */
    {
        safe_sqisign_ibz_t one_n;
        safe_sqisign_ibz_t zero_n;
        safe_sqisign_ibz_t sgn_a;
        safe_sqisign_ibz_t sgn_b;
        int ln = sqi_limbs_for_bits(n_bits);

        safe_sqisign_ibz_copy(&one_n, &safe_sqisign_ibz_const_one);
        safe_sqisign_ibz_copy(&zero_n, &safe_sqisign_ibz_const_zero);
        safe_sqisign_ibz_set_bound_ct(&one_n, n_bits);
        safe_sqisign_ibz_set_bound_ct(&zero_n, n_bits);
        safe_sqisign_ibz_cneg_ct(&sgn_a, &one_n, a_neg);
        safe_sqisign_ibz_cneg_ct(&sgn_b, &one_n, b_neg);

        mp_cmov(u_out.limbs, zero_n.limbs, ln, a_zero & ~b_zero);
        mp_cmov(v_out.limbs, sgn_b.limbs, ln, a_zero & ~b_zero);

        mp_cmov(u_out.limbs, sgn_a.limbs, ln, b_zero & ~a_zero);
        mp_cmov(v_out.limbs, zero_n.limbs, ln, b_zero & ~a_zero);

        mp_cmov(u_out.limbs, one_n.limbs, ln, a_zero & b_zero);
        mp_cmov(v_out.limbs, zero_n.limbs, ln, a_zero & b_zero);

        safe_pqc_zeroize(&one_n, sizeof(one_n));
        safe_pqc_zeroize(&zero_n, sizeof(zero_n));
        safe_pqc_zeroize(&sgn_a, sizeof(sgn_a));
        safe_pqc_zeroize(&sgn_b, sizeof(sgn_b));
    }

    safe_sqisign_ibz_copy(gcd, &g_val);
    safe_sqisign_ibz_copy(u, &u_out);
    safe_sqisign_ibz_copy(v, &v_out);

    safe_pqc_zeroize(&a_in, sizeof(a_in));
    safe_pqc_zeroize(&b_in, sizeof(b_in));
    safe_pqc_zeroize(&abs_a, sizeof(abs_a));
    safe_pqc_zeroize(&abs_b, sizeof(abs_b));
    safe_pqc_zeroize(&g_val, sizeof(g_val));
    safe_pqc_zeroize(&g_safe, sizeof(g_safe));
    safe_pqc_zeroize(&a_cop, sizeof(a_cop));
    safe_pqc_zeroize(&b_cop, sizeof(b_cop));
    safe_pqc_zeroize(&b_safe, sizeof(b_safe));
    safe_pqc_zeroize(&rem_ign, sizeof(rem_ign));
    safe_pqc_zeroize(&u0, sizeof(u0));
    safe_pqc_zeroize(&two_u0, sizeof(two_u0));
    safe_pqc_zeroize(&u0_sub, sizeof(u0_sub));
    safe_pqc_zeroize(&u_min, sizeof(u_min));
    safe_pqc_zeroize(&v_min, sizeof(v_min));
    safe_pqc_zeroize(&u_out, sizeof(u_out));
    safe_pqc_zeroize(&v_out, sizeof(v_out));
}

void safe_sqisign_ibz_crt_ct(
    safe_sqisign_ibz_t *x,
    const safe_sqisign_ibz_t *a1,
    const safe_sqisign_ibz_t *a2,
    const safe_sqisign_ibz_t *m1,
    const safe_sqisign_ibz_t *m2
) {
    safe_sqisign_ibz_t u;
    safe_sqisign_ibz_t r1;
    safe_sqisign_ibz_t r2;
    safe_sqisign_ibz_t diff_a;
    safe_sqisign_ibz_t prod;
    safe_sqisign_ibz_t h;
    safe_sqisign_ibz_t x0;

    safe_sqisign_ibz_mod_ct(&r1, a1, m1);
    safe_sqisign_ibz_mod_ct(&r2, a2, m2);
    (void)safe_sqisign_ibz_invmod_ct(&u, m1, m2);
    safe_sqisign_ibz_sub_ct(&diff_a, &r2, &r1);
    safe_sqisign_ibz_mul_ct(&prod, &diff_a, &u);
    safe_sqisign_ibz_mod_ct(&h, &prod, m2);
    safe_sqisign_ibz_mul_ct(&prod, m1, &h);
    safe_sqisign_ibz_add_ct(&x0, &r1, &prod);
    safe_sqisign_ibz_mul_ct(&prod, m1, m2);
    safe_sqisign_ibz_mod_ct(x, &x0, &prod);

    safe_pqc_zeroize(&u, sizeof(u));
    safe_pqc_zeroize(&r1, sizeof(r1));
    safe_pqc_zeroize(&r2, sizeof(r2));
    safe_pqc_zeroize(&diff_a, sizeof(diff_a));
    safe_pqc_zeroize(&prod, sizeof(prod));
    safe_pqc_zeroize(&h, sizeof(h));
    safe_pqc_zeroize(&x0, sizeof(x0));
}

int safe_sqisign_ibz_legendre_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *p
) {
    safe_sqisign_ibz_t a_red;
    uint64_t f[SAFE_SQISIGN_NLIMBS];
    uint64_t g[SAFE_SQISIGN_NLIMBS];
    uint64_t diff[SAFE_SQISIGN_NLIMBS];
    int m_bits = sqi_clamp_bitlen(p->bitlen);
    int l = sqi_limbs_for_bits(m_bits);
    int iters = 2 * m_bits;
    uint64_t neg_sym = UINT64_C(0);
    uint64_t f_is_one;
    int step;
    int j;

    safe_sqisign_ibz_mod_ct(&a_red, a, p);
    mp_copy(f, p->limbs, l);
    mp_copy(g, a_red.limbs, l);

    for (step = 0; step < iters; step++) {
        uint64_t active = ~mp_is_zero_mask(g, l);
        uint64_t g_odd = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (g[0] & UINT64_C(1))) & active;
        uint64_t g_lt_f = mp_lt_unsigned_mask(g, f, l) & g_odd;
        uint64_t f0_old = f[0];
        uint64_t g0_old = g[0];
        uint64_t swap_flip = ((f0_old & g0_old) >> 1) & UINT64_C(1);
        uint64_t f0_new;
        uint64_t div2_flip;

        /* Case 3b: g odd and g < f -> swap (f, g) and apply quadratic reciprocity. */
        mp_cswap(f, g, l, g_lt_f);
        neg_sym ^= swap_flip & (g_lt_f & UINT64_C(1));

        /* Now when g_odd is active, g >= f > 0: subtract f from g so g becomes even. */
        (void)mp_sub(diff, g, f, l);
        mp_cmov(g, diff, l, g_odd);

        /* Divide even g by 2 and apply (2 / f_new) flip whenever step is active. */
        f0_new = f[0];
        div2_flip = ((f0_new ^ (f0_new >> 1)) >> 1) & UINT64_C(1);
        neg_sym ^= div2_flip & (active & UINT64_C(1));

        for (j = 0; j < l - 1; j++) {
            uint64_t sh = (g[j] >> 1) | (g[j + 1] << 63);
            g[j] = safe_pqc_ct_select_u64(active, sh, g[j]);
        }
        g[l - 1] = safe_pqc_ct_select_u64(active, g[l - 1] >> 1, g[l - 1]);
    }

    f_is_one = mp_is_one_mask(f, l);
    safe_pqc_zeroize(&a_red, sizeof(a_red));
    safe_pqc_zeroize(f, sizeof(f));
    safe_pqc_zeroize(g, sizeof(g));
    safe_pqc_zeroize(diff, sizeof(diff));

    {
        int32_t sym = 1 - 2 * (int32_t)(neg_sym & UINT64_C(1));
        uint32_t mask32 = (uint32_t)f_is_one;
        return (int)(int32_t)((uint32_t)sym & mask32);
    }
}

/* =========================================================================
 * Block 4: Constant-Time CIOS Montgomery PowMod / Sqrt(-1), Masked Crossing-Latch
 * Cornacchia Two-Square Solver, and Theorem 2.1 Oversized-Prime Rerandomizer
 * ========================================================================= */

static void sqi_cios_mont_mul_ct(
    uint64_t *out,
    const uint64_t *a,
    const uint64_t *b,
    const uint64_t *n,
    uint64_t n0_inv,
    int l
) {
    uint64_t t[SAFE_SQISIGN_NLIMBS + 2];
    uint64_t diff[SAFE_SQISIGN_NLIMBS];
    uint64_t borrow;
    uint64_t take;
    uint64_t mask;
    int i;
    int j;

    mp_zero(t, l + 2);
    for (i = 0; i < l; i++) {
        uint64_t carry = UINT64_C(0);
        uint64_t ai = a[i];
        uint64_t c_top;
        uint64_t m;
        uint64_t hi;
        uint64_t lo;
        uint64_t c1;
        uint64_t c2;

        for (j = 0; j < l; j++) {
            safe_pqc_mul64_u128(ai, b[j], &hi, &lo);
            lo = safe_pqc_add64_carry(lo, t[j], UINT64_C(0), &c1);
            hi += c1;
            lo = safe_pqc_add64_carry(lo, carry, UINT64_C(0), &c2);
            carry = hi + c2;
            t[j] = lo;
        }
        t[l] = safe_pqc_add64_carry(t[l], carry, UINT64_C(0), &c_top);
        t[l + 1] += c_top;

        m = t[0] * n0_inv;
        safe_pqc_mul64_u128(m, n[0], &hi, &lo);
        (void)safe_pqc_add64_carry(lo, t[0], UINT64_C(0), &c1);
        carry = hi + c1;
        for (j = 1; j < l; j++) {
            safe_pqc_mul64_u128(m, n[j], &hi, &lo);
            lo = safe_pqc_add64_carry(lo, t[j], UINT64_C(0), &c1);
            hi += c1;
            lo = safe_pqc_add64_carry(lo, carry, UINT64_C(0), &c2);
            carry = hi + c2;
            t[j - 1] = lo;
        }
        t[l - 1] = safe_pqc_add64_carry(t[l], carry, UINT64_C(0), &c_top);
        t[l] = t[l + 1] + c_top;
        t[l + 1] = UINT64_C(0);
    }

    borrow = mp_sub(diff, t, n, l);
    take = t[l] | (borrow ^ UINT64_C(1));
    mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
    for (j = 0; j < l; j++) {
        out[j] = safe_pqc_ct_select_u64(mask, diff[j], t[j]);
    }

    safe_pqc_zeroize(t, sizeof(t));
    safe_pqc_zeroize(diff, sizeof(diff));
}

/* Computes r2 = 2^(128 * l) mod n for odd n > 1 via 128*l shift-subtract doublings. */
static void sqi_mont_r2_ct(uint64_t *r2, const uint64_t *n, int l) {
    uint64_t rem[SAFE_SQISIGN_NLIMBS];
    uint64_t diff[SAFE_SQISIGN_NLIMBS];
    int total_bits = 128 * l;
    int step;
    int j;

    mp_zero(rem, l);
    rem[0] = UINT64_C(1);
    /* If n == 1 (degenerate), 1 mod 1 = 0; for odd n >= 3, 1 < n holds initially. */
    for (step = 0; step < total_bits; step++) {
        uint64_t carry = rem[l - 1] >> 63;
        uint64_t borrow;
        uint64_t take;
        uint64_t mask;

        for (j = l - 1; j > 0; j--) {
            rem[j] = (rem[j] << 1) | (rem[j - 1] >> 63);
        }
        rem[0] <<= 1;

        borrow = mp_sub(diff, rem, n, l);
        take = carry | (borrow ^ UINT64_C(1));
        mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
        mp_cmov(rem, diff, l, mask);
    }

    mp_copy(r2, rem, l);
    safe_pqc_zeroize(rem, sizeof(rem));
    safe_pqc_zeroize(diff, sizeof(diff));
}

int safe_sqisign_ibz_pow_mod_ct(
    safe_sqisign_ibz_t *pow_out,
    const safe_sqisign_ibz_t *x,
    const safe_sqisign_ibz_t *e,
    const safe_sqisign_ibz_t *p
) {
    safe_sqisign_ibz_t p_work;
    safe_sqisign_ibz_t x_red;
    uint64_t r2[SAFE_SQISIGN_NLIMBS];
    uint64_t one_raw[SAFE_SQISIGN_NLIMBS];
    uint64_t table[16][SAFE_SQISIGN_NLIMBS];
    uint64_t x_mont[SAFE_SQISIGN_NLIMBS];
    uint64_t acc[SAFE_SQISIGN_NLIMBS];
    uint64_t chosen[SAFE_SQISIGN_NLIMBS];
    int p_bits = sqi_clamp_bitlen(p->bitlen);
    int l = sqi_limbs_for_bits(p_bits);
    int le = sqi_limbs_for_bits(e->bitlen);
    uint64_t is_pos = ~sqi_sign_mask(p);
    uint64_t is_odd = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (p->limbs[0] & UINT64_C(1)));
    uint64_t valid_p = is_pos & is_odd;
    uint64_t p_is_one = valid_p & mp_is_one_mask(p->limbs, l);
    uint64_t use_dummy = (~valid_p) | p_is_one;
    uint64_t keep_out = valid_p & ~p_is_one;
    uint64_t n0_inv;
    unsigned k;
    int li;
    int nib_idx;

    safe_sqisign_ibz_copy(&p_work, p);
    mp_cmov(p_work.limbs, safe_sqisign_ibz_const_three.limbs, l, use_dummy);
    if (p_work.bitlen < 3) {
        p_work.bitlen = 3;
        l = 1;
    }

    safe_sqisign_ibz_mod_ct(&x_red, x, &p_work);
    n0_inv = UINT64_C(0) - sqi_inv64_odd(p_work.limbs[0]);
    sqi_mont_r2_ct(r2, p_work.limbs, l);

    mp_zero(one_raw, l);
    one_raw[0] = UINT64_C(1);

    sqi_cios_mont_mul_ct(table[0], one_raw, r2, p_work.limbs, n0_inv, l);
    sqi_cios_mont_mul_ct(x_mont, x_red.limbs, r2, p_work.limbs, n0_inv, l);
    mp_copy(table[1], x_mont, l);
    for (k = 2U; k < 16U; k++) {
        sqi_cios_mont_mul_ct(table[k], table[k - 1U], x_mont, p_work.limbs, n0_inv, l);
    }

    mp_copy(acc, table[0], l);
    for (li = le - 1; li >= 0; li--) {
        uint64_t ew = e->limbs[li] & ~sqi_sign_mask(e);
        for (nib_idx = 15; nib_idx >= 0; nib_idx--) {
            uint32_t nib = (uint32_t)((ew >> 60) & UINT64_C(0xf));
            ew <<= 4;

            sqi_cios_mont_mul_ct(acc, acc, acc, p_work.limbs, n0_inv, l);
            sqi_cios_mont_mul_ct(acc, acc, acc, p_work.limbs, n0_inv, l);
            sqi_cios_mont_mul_ct(acc, acc, acc, p_work.limbs, n0_inv, l);
            sqi_cios_mont_mul_ct(acc, acc, acc, p_work.limbs, n0_inv, l);

            mp_zero(chosen, l);
            for (k = 0U; k < 16U; k++) {
                uint64_t eq_m = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(k, nib));
                mp_cmov(chosen, table[k], l, eq_m);
            }
            sqi_cios_mont_mul_ct(acc, acc, chosen, p_work.limbs, n0_inv, l);
        }
    }

    safe_sqisign_ibz_init(pow_out);
    sqi_cios_mont_mul_ct(pow_out->limbs, acc, one_raw, p_work.limbs, n0_inv, l);
    for (li = 0; li < l; li++) {
        pow_out->limbs[li] &= keep_out;
    }
    pow_out->bitlen = (int)safe_pqc_ct_select_u32((uint32_t)keep_out, (uint32_t)sqi_clamp_bitlen(p->bitlen), 1U);

    safe_pqc_zeroize(&p_work, sizeof(p_work));
    safe_pqc_zeroize(&x_red, sizeof(x_red));
    safe_pqc_zeroize(r2, sizeof(r2));
    safe_pqc_zeroize(one_raw, sizeof(one_raw));
    safe_pqc_zeroize(table, sizeof(table));
    safe_pqc_zeroize(x_mont, sizeof(x_mont));
    safe_pqc_zeroize(acc, sizeof(acc));
    safe_pqc_zeroize(chosen, sizeof(chosen));
    return -(int)(valid_p & UINT64_C(1));
}

int safe_sqisign_ibz_sqrt_m1_mod_ct(
    safe_sqisign_ibz_t *res,
    const safe_sqisign_ibz_t *n
) {
    safe_sqisign_ibz_t n_work;
    safe_sqisign_ibz_t five;
    safe_sqisign_ibz_t base_a;
    safe_sqisign_ibz_t exp_q;
    safe_sqisign_ibz_t root;
    uint32_t a32;
    uint32_t a_nz;
    int n_bits = sqi_clamp_bitlen(n->bitlen);
    int l = sqi_limbs_for_bits(n_bits);
    uint64_t is_pos = ~sqi_sign_mask(n);
    uint64_t is_1mod4 = safe_pqc_ct_eq_u64(n->limbs[0] & UINT64_C(3), UINT64_C(1));
    uint64_t gt_one = ~mp_is_one_mask(n->limbs, l) & ~mp_is_zero_mask(n->limbs, l);
    uint64_t valid_n = is_pos & is_1mod4 & gt_one;
    uint64_t ok_mask;
    int i;

    safe_sqisign_ibz_set(&five, 5, 4);
    safe_sqisign_ibz_set_bound_ct(&five, sqi_int_max(n_bits, 4));
    safe_sqisign_ibz_copy(&n_work, n);
    if (n_work.bitlen < 4) {
        safe_sqisign_ibz_set_bound_ct(&n_work, 4);
        l = sqi_limbs_for_bits(n_work.bitlen);
    }
    mp_cmov(n_work.limbs, five.limbs, l, ~valid_n);

    a32 = safe_sqisign_find_jacobi_minus_one_ct(&n_work);
    a_nz = ~safe_pqc_ct_is_zero_u32(a32);
    a32 = safe_pqc_ct_select_u32(a_nz, a32, 2U);

    safe_sqisign_ibz_set_u64(&base_a, (uint64_t)a32, 65);
    safe_sqisign_ibz_div_2exp_ct(&exp_q, &n_work, 2U);
    (void)safe_sqisign_ibz_pow_mod_ct(&root, &base_a, &exp_q, &n_work);

    /* Verify root^2 + 1 == 0 (mod n_work) using double-width product + mod_ct. */
    {
        uint64_t sq_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t rem_w[SAFE_SQISIGN_NLIMBS];
        uint64_t nm1[SAFE_SQISIGN_NLIMBS];
        uint64_t one_w[SAFE_SQISIGN_NLIMBS];

        mp_zero(one_w, l);
        one_w[0] = UINT64_C(1);
        (void)mp_sub(nm1, n_work.limbs, one_w, l);

        mp_mul_unsigned_ct(sq_w, 2 * l, root.limbs, l, root.limbs, l);
        mp_ct_divmod_unsigned(NULL, rem_w, sq_w, 2 * l, n_work.limbs, l);
        ok_mask = valid_n & safe_pqc_ct_mask64_from_u32(a_nz) & mp_eq_mask(rem_w, nm1, l);

        safe_pqc_zeroize(sq_w, sizeof(sq_w));
        safe_pqc_zeroize(rem_w, sizeof(rem_w));
        safe_pqc_zeroize(nm1, sizeof(nm1));
    }

    for (i = 0; i < l; i++) {
        root.limbs[i] &= ok_mask;
    }
    root.bitlen = (int)safe_pqc_ct_select_u32((uint32_t)ok_mask, (uint32_t)n_bits, 1U);
    safe_sqisign_ibz_copy(res, &root);

    safe_pqc_zeroize(&n_work, sizeof(n_work));
    safe_pqc_zeroize(&five, sizeof(five));
    safe_pqc_zeroize(&base_a, sizeof(base_a));
    safe_pqc_zeroize(&exp_q, sizeof(exp_q));
    safe_pqc_zeroize(&root, sizeof(root));
    return -(int)(ok_mask & UINT64_C(1));
}

int safe_sqisign_ibz_cornacchia_prime_ct(
    safe_sqisign_ibz_t *x,
    safe_sqisign_ibz_t *y,
    const safe_sqisign_ibz_t *p
) {
    safe_sqisign_ibz_t p_in;
    safe_sqisign_ibz_t p_work;
    safe_sqisign_ibz_t five;
    safe_sqisign_ibz_t root;
    safe_sqisign_ibz_t sqrt_p;
    safe_sqisign_ibz_t x_cand;
    safe_sqisign_ibz_t y_cand;
    uint64_t u[SAFE_SQISIGN_NLIMBS];
    uint64_t v[SAFE_SQISIGN_NLIMBS];
    uint64_t cu[SAFE_SQISIGN_NLIMBS];
    uint64_t cv[SAFE_SQISIGN_NLIMBS];
    uint64_t s_limbs[SAFE_SQISIGN_NLIMBS];
    uint64_t v_hi[SAFE_SQISIGN_NLIMBS];
    uint64_t cv_sh[SAFE_SQISIGN_NLIMBS];
    uint64_t diff_u[SAFE_SQISIGN_NLIMBS];
    uint64_t sum_cu[SAFE_SQISIGN_NLIMBS];
    int p_bits;
    int work_bits;
    int l;
    int step;
    uint64_t is_pos;
    uint64_t is_zero;
    uint64_t is_one;
    uint64_t is_two;
    uint64_t is_odd_1mod4;
    uint64_t root_ok;

    safe_sqisign_ibz_copy(&p_in, p);
    p_bits = sqi_clamp_bitlen(p_in.bitlen);
    work_bits = sqi_int_max(p_bits, 4);
    l = sqi_limbs_for_bits(work_bits);

    is_pos = ~sqi_sign_mask(&p_in);
    is_zero = mp_is_zero_mask(p_in.limbs, sqi_limbs_for_bits(p_bits));
    is_one = is_pos & mp_is_one_mask(p_in.limbs, sqi_limbs_for_bits(p_bits));
    {
        uint64_t two_arr[SAFE_SQISIGN_NLIMBS];
        int lp = sqi_limbs_for_bits(p_bits);
        mp_zero(two_arr, lp);
        two_arr[0] = UINT64_C(2);
        is_two = is_pos & mp_eq_mask(p_in.limbs, two_arr, lp);
    }
    is_odd_1mod4 = is_pos & (~is_zero) & (~is_one) &
                   safe_pqc_ct_eq_u64(p_in.limbs[0] & UINT64_C(3), UINT64_C(1));

    /* Substitute dummy prime 5 on non-(1 mod 4) inputs so control flow is uniform. */
    safe_sqisign_ibz_set(&five, 5, 4);
    safe_sqisign_ibz_set_bound_ct(&five, work_bits);
    safe_sqisign_ibz_copy(&p_work, &p_in);
    safe_sqisign_ibz_set_bound_ct(&p_work, work_bits);
    mp_cmov(p_work.limbs, five.limbs, l, ~is_odd_1mod4);

    root_ok = safe_pqc_ct_mask64_from_u32(
        (uint32_t)safe_sqisign_ibz_sqrt_m1_mod_ct(&root, &p_work)
    );
    /* Substitute dummy root = 2 when p_work is composite without sqrt(-1). */
    {
        uint64_t two_root[SAFE_SQISIGN_NLIMBS];
        mp_zero(two_root, l);
        two_root[0] = UINT64_C(2);
        mp_cmov(p_work.limbs, five.limbs, l, ~root_ok);
        mp_cmov(root.limbs, two_root, l, ~root_ok);
    }

    safe_sqisign_ibz_sqrt_floor_ct(&sqrt_p, &p_work);
    mp_zero(s_limbs, l);
    mp_copy(s_limbs, sqrt_p.limbs, sqi_int_min(l, sqi_limbs_for_bits(sqrt_p.bitlen)));

    mp_copy(u, p_work.limbs, l);
    mp_copy(v, root.limbs, l);
    mp_zero(cu, l);
    mp_zero(cv, l);
    cv[0] = UINT64_C(1);

    /*
     * Provably terminating constant-time crossing-latch 2D Euclidean reduction:
     * maintains exact invariant u * cv + v * cu == p with 0 <= u, v, cu, cv <= p
     * and decreases bitsize(u) + bitsize(v) by >= 1 on every active step until
     * v <= floor(sqrt(p)), reaching v^2 + cv^2 == p within <= work_bits steps.
     */
    for (step = 0; step < work_bits + 2; step++) {
        uint64_t v_gt_s = mp_lt_unsigned_mask(s_limbs, v, l);
        uint64_t active = v_gt_s & ~mp_is_zero_mask(v, l);
        unsigned ba = mp_bitsize_ct(u, l);
        unsigned bb = mp_bitsize_ct(v, l);
        uint32_t ge_ab = safe_pqc_ct_le_u32((uint32_t)bb, (uint32_t)ba);
        uint32_t k = ((uint32_t)ba - (uint32_t)bb) & ge_ab & (uint32_t)active;
        uint64_t over_mask;
        uint32_t k_eff;
        uint64_t swap_uv;

        mp_copy(v_hi, v, l);
        mp_ct_shl_bits(v_hi, l, k);
        over_mask = mp_lt_unsigned_mask(u, v_hi, l) & active;
        k_eff = k - ((uint32_t)over_mask & 1U);

        /* v_sub = over ? (v_hi >> 1) : v_hi. */
        {
            uint64_t v_shr1[SAFE_SQISIGN_NLIMBS];
            int j;
            for (j = 0; j < l - 1; j++) {
                v_shr1[j] = (v_hi[j] >> 1) | (v_hi[j + 1] << 63);
            }
            v_shr1[l - 1] = v_hi[l - 1] >> 1;
            mp_cmov(v_hi, v_shr1, l, over_mask);
            safe_pqc_zeroize(v_shr1, sizeof(v_shr1));
        }

        mp_copy(cv_sh, cv, l);
        mp_ct_shl_bits(cv_sh, l, k_eff);

        (void)mp_sub(diff_u, u, v_hi, l);
        (void)mp_add(sum_cu, cu, cv_sh, l);
        mp_cmov(u, diff_u, l, active);
        mp_cmov(cu, sum_cu, l, active);

        swap_uv = mp_lt_unsigned_mask(u, v, l) & active;
        mp_cswap(u, v, l, swap_uv);
        mp_cswap(cu, cv, l, swap_uv);
    }

    /* Canonicalize 0 <= x <= y, merge p=1 and p=2 cases, and verify x^2 + y^2 == p. */
    {
        uint64_t swap_xy = mp_lt_unsigned_mask(cv, v, l);
        uint64_t zero_arr[SAFE_SQISIGN_NLIMBS];
        uint64_t one_arr[SAFE_SQISIGN_NLIMBS];
        uint64_t x2_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t y2_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t sum_w[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t p_ext[2 * SAFE_SQISIGN_NLIMBS + 2];
        uint64_t odd_ok;
        uint64_t final_ok;
        int out_blen = sqi_clamp_bitlen(((work_bits + 1) >> 1) + 2);
        int j;

        mp_cswap(v, cv, l, swap_xy);

        mp_mul_unsigned_ct(x2_w, 2 * l, v, l, v, l);
        mp_mul_unsigned_ct(y2_w, 2 * l, cv, l, cv, l);
        (void)mp_add(sum_w, x2_w, y2_w, 2 * l);

        mp_zero(p_ext, 2 * l);
        mp_copy(p_ext, p_work.limbs, l);
        odd_ok = is_odd_1mod4 & root_ok & mp_eq_mask(sum_w, p_ext, 2 * l);
        final_ok = is_one | is_two | odd_ok;

        mp_zero(zero_arr, l);
        mp_zero(one_arr, l);
        one_arr[0] = UINT64_C(1);

        mp_cmov(v, zero_arr, l, is_one);
        mp_cmov(cv, one_arr, l, is_one);
        mp_cmov(v, one_arr, l, is_two);
        mp_cmov(cv, one_arr, l, is_two);

        for (j = 0; j < l; j++) {
            v[j] &= final_ok;
            cv[j] &= final_ok;
        }

        safe_sqisign_ibz_init(&x_cand);
        safe_sqisign_ibz_init(&y_cand);
        mp_copy(x_cand.limbs, v, l);
        mp_copy(y_cand.limbs, cv, l);
        x_cand.bitlen = (int)safe_pqc_ct_select_u32((uint32_t)final_ok, (uint32_t)out_blen, 1U);
        y_cand.bitlen = (int)safe_pqc_ct_select_u32((uint32_t)final_ok, (uint32_t)out_blen, 1U);
        safe_sqisign_ibz_copy(x, &x_cand);
        safe_sqisign_ibz_copy(y, &y_cand);

        safe_pqc_zeroize(x2_w, sizeof(x2_w));
        safe_pqc_zeroize(y2_w, sizeof(y2_w));
        safe_pqc_zeroize(sum_w, sizeof(sum_w));
        safe_pqc_zeroize(p_ext, sizeof(p_ext));
        safe_pqc_zeroize(&p_in, sizeof(p_in));
        safe_pqc_zeroize(&p_work, sizeof(p_work));
        safe_pqc_zeroize(&five, sizeof(five));
        safe_pqc_zeroize(&root, sizeof(root));
        safe_pqc_zeroize(&sqrt_p, sizeof(sqrt_p));
        safe_pqc_zeroize(&x_cand, sizeof(x_cand));
        safe_pqc_zeroize(&y_cand, sizeof(y_cand));
        safe_pqc_zeroize(u, sizeof(u));
        safe_pqc_zeroize(v, sizeof(v));
        safe_pqc_zeroize(cu, sizeof(cu));
        safe_pqc_zeroize(cv, sizeof(cv));
        safe_pqc_zeroize(s_limbs, sizeof(s_limbs));
        safe_pqc_zeroize(v_hi, sizeof(v_hi));
        safe_pqc_zeroize(cv_sh, sizeof(cv_sh));
        safe_pqc_zeroize(diff_u, sizeof(diff_u));
        safe_pqc_zeroize(sum_cu, sizeof(sum_cu));
        return (int)(final_ok & UINT64_C(1));
    }
}

void safe_sqisign_quat_alg_coord_mul_mod_ct(
    safe_sqisign_vec_4_t *res,
    const safe_sqisign_vec_4_t *a,
    const safe_sqisign_vec_4_t *b,
    const safe_sqisign_ibz_t *pinfty_p,
    const safe_sqisign_ibz_t *norm
) {
    safe_sqisign_ibz_t p_mod;
    safe_sqisign_ibz_t prod;
    safe_sqisign_ibz_t t1;
    safe_sqisign_vec_4_t sum;
    int i;

    safe_sqisign_ibz_mod_ct(&p_mod, pinfty_p, norm);
    for (i = 0; i < 4; i++) {
        safe_sqisign_ibz_init(&sum.v[i]);
    }

    /* 1-coordinate: (a0*b0 - a1*b1) - p*(a2*b2 + a3*b3) mod norm */
    safe_sqisign_ibz_mul_ct(&prod, &a->v[2], &b->v[2]);
    safe_sqisign_ibz_mul_ct(&t1, &a->v[3], &b->v[3]);
    safe_sqisign_ibz_add_ct(&t1, &prod, &t1);
    safe_sqisign_ibz_mod_ct(&t1, &t1, norm);
    safe_sqisign_ibz_mul_ct(&t1, &t1, &p_mod);

    safe_sqisign_ibz_mul_ct(&prod, &a->v[0], &b->v[0]);
    safe_sqisign_ibz_sub_ct(&sum.v[0], &prod, &t1);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[1], &b->v[1]);
    safe_sqisign_ibz_sub_ct(&sum.v[0], &sum.v[0], &prod);
    safe_sqisign_ibz_mod_ct(&sum.v[0], &sum.v[0], norm);

    /* i-coordinate: (a0*b1 + a1*b0) + p*(a2*b3 - a3*b2) mod norm */
    safe_sqisign_ibz_mul_ct(&prod, &a->v[2], &b->v[3]);
    safe_sqisign_ibz_mul_ct(&t1, &a->v[3], &b->v[2]);
    safe_sqisign_ibz_sub_ct(&t1, &prod, &t1);
    safe_sqisign_ibz_mod_ct(&t1, &t1, norm);
    safe_sqisign_ibz_mul_ct(&t1, &t1, &p_mod);

    safe_sqisign_ibz_mul_ct(&prod, &a->v[0], &b->v[1]);
    safe_sqisign_ibz_add_ct(&sum.v[1], &t1, &prod);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[1], &b->v[0]);
    safe_sqisign_ibz_add_ct(&sum.v[1], &sum.v[1], &prod);
    safe_sqisign_ibz_mod_ct(&sum.v[1], &sum.v[1], norm);

    /* j-coordinate: a0*b2 + a2*b0 - a1*b3 + a3*b1 mod norm */
    safe_sqisign_ibz_mul_ct(&prod, &a->v[0], &b->v[2]);
    safe_sqisign_ibz_mul_ct(&t1, &a->v[2], &b->v[0]);
    safe_sqisign_ibz_add_ct(&sum.v[2], &prod, &t1);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[1], &b->v[3]);
    safe_sqisign_ibz_sub_ct(&sum.v[2], &sum.v[2], &prod);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[3], &b->v[1]);
    safe_sqisign_ibz_add_ct(&sum.v[2], &sum.v[2], &prod);
    safe_sqisign_ibz_mod_ct(&sum.v[2], &sum.v[2], norm);

    /* ij-coordinate: a0*b3 + a3*b0 - a2*b1 + a1*b2 mod norm */
    safe_sqisign_ibz_mul_ct(&prod, &a->v[0], &b->v[3]);
    safe_sqisign_ibz_mul_ct(&t1, &a->v[3], &b->v[0]);
    safe_sqisign_ibz_add_ct(&sum.v[3], &prod, &t1);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[2], &b->v[1]);
    safe_sqisign_ibz_sub_ct(&sum.v[3], &sum.v[3], &prod);
    safe_sqisign_ibz_mul_ct(&prod, &a->v[1], &b->v[2]);
    safe_sqisign_ibz_add_ct(&sum.v[3], &sum.v[3], &prod);
    safe_sqisign_ibz_mod_ct(&sum.v[3], &sum.v[3], norm);

    for (i = 0; i < 4; i++) {
        safe_sqisign_ibz_copy(&res->v[i], &sum.v[i]);
    }

    safe_pqc_zeroize(&p_mod, sizeof(p_mod));
    safe_pqc_zeroize(&prod, sizeof(prod));
    safe_pqc_zeroize(&t1, sizeof(t1));
    safe_pqc_zeroize(&sum, sizeof(sum));
}

void safe_sqisign_quat_alg_norm_int_ct(
    safe_sqisign_ibz_t *nrd_out,
    const safe_sqisign_quat_alg_elem_t *elem,
    const safe_sqisign_quat_alg_t *alg
) {
    safe_sqisign_ibz_t t1;
    safe_sqisign_ibz_t t2;
    safe_sqisign_ibz_t acc;

    safe_sqisign_ibz_mul_ct(&t1, &elem->coord.v[2], &elem->coord.v[2]);
    safe_sqisign_ibz_mul_ct(&t2, &elem->coord.v[3], &elem->coord.v[3]);
    safe_sqisign_ibz_add_ct(&acc, &t1, &t2);
    safe_sqisign_ibz_mul_ct(&acc, &acc, &alg->p);

    safe_sqisign_ibz_mul_ct(&t1, &elem->coord.v[0], &elem->coord.v[0]);
    safe_sqisign_ibz_add_ct(&acc, &acc, &t1);
    safe_sqisign_ibz_mul_ct(&t2, &elem->coord.v[1], &elem->coord.v[1]);
    safe_sqisign_ibz_add_ct(nrd_out, &acc, &t2);

    safe_pqc_zeroize(&t1, sizeof(t1));
    safe_pqc_zeroize(&t2, sizeof(t2));
    safe_pqc_zeroize(&acc, sizeof(acc));
}

static void sqi_select_o0_entry_ct(
    safe_sqisign_vec_4_t *out,
    const safe_sqisign_o0_gen128_t table[16],
    uint32_t idx
) {
    uint32_t target = idx & UINT32_C(15);
    uint64_t picked[4][2];
    unsigned k;
    int c;

    for (c = 0; c < 4; c++) {
        picked[c][0] = UINT64_C(0);
        picked[c][1] = UINT64_C(0);
    }

    for (k = 0U; k < 16U; k++) {
        uint64_t eq_m = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(k, target));
        for (c = 0; c < 4; c++) {
            picked[c][0] = safe_pqc_ct_select_u64(eq_m, table[k].coord[c][0], picked[c][0]);
            picked[c][1] = safe_pqc_ct_select_u64(eq_m, table[k].coord[c][1], picked[c][1]);
        }
    }

    for (c = 0; c < 4; c++) {
        safe_sqisign_ibz_copy_digits_ct(&out->v[c], picked[c], 2);
    }
    safe_pqc_zeroize(picked, sizeof(picked));
}

static const safe_sqisign_o0_gen128_t *sqi_choose_builtin_table(
    const safe_sqisign_quat_alg_t *alg
) {
    /*
     * Distinguish SQIsign Round-3 levels by public ramified prime p_infty:
     *   p324_3:  3 * 2^324 - 1 (bitlen 327, top limb 5 = 0x2f)
     *   p500_27: 27 * 2^500 - 1 (bitlen 506, top limb 7 = 0x1afffffffffffff)
     *   p664_17: 17 * 2^664 - 1 (bitlen 670, top limb 10 = 0x10ffffff)
     */
    int lp = sqi_limbs_for_bits(alg->p.bitlen);
    if (lp >= 11 && alg->p.limbs[10] == UINT64_C(0x10ffffff)) {
        return safe_sqisign_o0_table_p664_17;
    }
    if (lp >= 8 && alg->p.limbs[7] == UINT64_C(0x01afffffffffffff)) {
        return safe_sqisign_o0_table_p500_27;
    }
    return safe_sqisign_o0_table_p324_3;
}

int safe_sqisign_coprime_rerand_ct(
    safe_sqisign_quat_alg_elem_t *gen_rerand_out,
    const safe_sqisign_ibz_t *norm,
    const safe_sqisign_quat_alg_t *alg,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2,
    const safe_sqisign_o0_gen128_t custom_table[16]
) {
    const safe_sqisign_o0_gen128_t *tbl =
        (custom_table != NULL) ? custom_table : sqi_choose_builtin_table(alg);
    safe_sqisign_ibz_t norm_work;
    safe_sqisign_ibz_t three;
    safe_sqisign_vec_4_t g0;
    safe_sqisign_vec_4_t g1;
    safe_sqisign_vec_4_t g2;
    safe_sqisign_vec_4_t prod01;
    int work_bits = sqi_int_max(sqi_clamp_bitlen(norm->bitlen), 4);
    int ln = sqi_limbs_for_bits(work_bits);
    uint64_t is_pos = ~sqi_sign_mask(norm);
    uint64_t is_zero = mp_is_zero_mask(norm->limbs, sqi_limbs_for_bits(norm->bitlen));
    uint64_t is_one = is_pos & mp_is_one_mask(norm->limbs, sqi_limbs_for_bits(norm->bitlen));
    uint64_t valid_mask = is_pos & (~is_zero) & (~is_one);
    int i;
    int j;

    safe_sqisign_ibz_set(&three, 3, 4);
    safe_sqisign_ibz_set_bound_ct(&three, work_bits);
    safe_sqisign_ibz_copy(&norm_work, norm);
    safe_sqisign_ibz_set_bound_ct(&norm_work, work_bits);
    mp_cmov(norm_work.limbs, three.limbs, ln, ~valid_mask);

    sqi_select_o0_entry_ct(&g0, tbl, idx0);
    sqi_select_o0_entry_ct(&g1, tbl, idx1);
    sqi_select_o0_entry_ct(&g2, tbl, idx2);

    safe_sqisign_quat_alg_coord_mul_mod_ct(&prod01, &g0, &g1, &alg->p, &norm_work);
    safe_sqisign_quat_alg_coord_mul_mod_ct(&gen_rerand_out->coord, &prod01, &g2, &alg->p, &norm_work);
    for (i = 0; i < 4; i++) {
        for (j = 0; j < SAFE_SQISIGN_NLIMBS; j++) {
            gen_rerand_out->coord.v[i].limbs[j] &= valid_mask;
        }
        gen_rerand_out->coord.v[i].bitlen = (int)safe_pqc_ct_select_u32(
            (uint32_t)valid_mask,
            (uint32_t)gen_rerand_out->coord.v[i].bitlen,
            1U
        );
    }
    safe_sqisign_ibz_set(&gen_rerand_out->denom, 1, 2);

    safe_pqc_zeroize(&norm_work, sizeof(norm_work));
    safe_pqc_zeroize(&three, sizeof(three));
    safe_pqc_zeroize(&g0, sizeof(g0));
    safe_pqc_zeroize(&g1, sizeof(g1));
    safe_pqc_zeroize(&g2, sizeof(g2));
    safe_pqc_zeroize(&prod01, sizeof(prod01));
    return (int)(valid_mask & UINT64_C(1));
}
