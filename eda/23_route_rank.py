"""One error-driven routing hypothesis: no cohort ranks for the ungraded M07 course."""
from pathlib import Path
import importlib.util
import sys

spec=importlib.util.spec_from_file_location('calibration',Path(__file__).with_name('16_calibration_blend.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

if __name__=='__main__':
    for seed in [int(x) for x in sys.argv[1:]] or [42,137]:
        module.derive(seed,['cat_clean_rank','cat_clean'],'route_m07',route='m07_rank_free')
