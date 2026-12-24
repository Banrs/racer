#!/bin/zsh
# build.sh OUT   compiles the wind tunnel (macOS, Xcode command line tools)
clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation ${0:A:h}/tunnel.mm -o $1
