# STD_PACPLOT - Plot STUDY PAC caches

`std_pacplot` reads EEGPrep-owned PAC caches through `std_readpac` and plots
PAC magnitude over time and amplitude frequency.

Use `std_pac` first to compute channel PAC caches. Range options such as
`timerange` and `freqrange` are applied by the cache reader, so scripted and
console calls see the same data that the plot displays.

Use `channels2` to select stored phase channels by number, starting at 1.
For a cluster cache, use `clusters2` to select phase clusters. Without a
selection, the plot averages all stored phase channels or clusters.

See also: STD_PAC, STD_READPAC
