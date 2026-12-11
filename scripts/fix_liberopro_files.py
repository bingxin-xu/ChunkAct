#!/usr/bin/env python3
"""Six files of the rpent-liberopro 0.2.0 package are broken (empty init states and a missing (And) level in the BDDL of
libero_spatial_task t3 / t7 and libero_10_task t2).  Replace them with the copies of the LIBERO-Pro dataset on Hugging Face.
The packaged files are kept next to the new ones as *.pkg_orig.

    .venv/bin/python scripts/fix_liberopro_files.py
"""
import importlib.util, pathlib, shutil
from huggingface_hub import hf_hub_download

FILES = [
    "init_files/libero_spatial_task/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.pruned_init",
    "init_files/libero_spatial_task/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.pruned_init",
    "init_files/libero_10_task/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.pruned_init",
    "bddl_files/libero_spatial_task/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.bddl",
    "bddl_files/libero_spatial_task/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.bddl",
    "bddl_files/libero_10_task/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl",
]
root = pathlib.Path(list(importlib.util.find_spec("liberopro").submodule_search_locations)[0]) / "liberopro"
for rel in FILES:
    src = hf_hub_download("zhouxueyang/LIBERO-Pro", rel, repo_type="dataset")
    dst = root / rel
    if not pathlib.Path(str(dst) + ".pkg_orig").exists():
        shutil.copy(dst, str(dst) + ".pkg_orig")
    shutil.copy(src, dst)
    print("fixed", dst)
