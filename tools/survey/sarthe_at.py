"""North-up gridded crop around a lap station: python sarthe_at.py <s> [half] [mpp] [flight] [npz|-] [src: osm|npz]"""
import sys
from sarthe_zoneview import box_at, main
s = int(sys.argv[1]); half = float(sys.argv[2]) if len(sys.argv) > 2 else 30
mpp = sys.argv[3] if len(sys.argv) > 3 else '0.1'; flight = sys.argv[4] if len(sys.argv) > 4 else '2025'
npz = sys.argv[5] if len(sys.argv) > 5 else '-'; src = sys.argv[6] if len(sys.argv) > 6 else 'osm'
E0, N0, E1, N1 = box_at(s, half, src)
main(['', f's{s}', f'{E0:.1f}', f'{N0:.1f}', f'{E1:.1f}', f'{N1:.1f}', mpp, flight, npz, 'osm'])
