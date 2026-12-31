# Automorphic Physics & Arithmetic Geometry Engine Suite (macOS / Apple Silicon)
# Author: Cameron Buccellato (2026)

CC := clang
PYTHON ?= python3

CFLAGS_COMMON := -std=c11 -Wall -Wextra -Werror -fPIC -shared -fno-fast-math -ffp-contract=off -pthread
CFLAGS_PROD   := $(CFLAGS_COMMON) -O3
CFLAGS_UBSAN  := $(CFLAGS_COMMON) -O1 -g -fsanitize=undefined,bounds -fno-sanitize-recover=all

ENG_AUTO   := engines/gln_automorphic_engine
ENG_HR     := engines/gln_higher_rank_engine
ENG_FR     := engines/gln_frontier_engine
ENG_SA     := engines/gln_spectral_arithmetic_engine
ENG_ADELIC := engines/gln_adelic_spectral_engine
ENG_LG     := engines/gln_langlands_gravity_engine
ENG_QB     := engines/gln_quantum_bootstrap_engine

AUTO_SRCS   := $(ENG_AUTO)/csrc/automorphic_spectral.c $(ENG_AUTO)/csrc/motivic_frobenius.c $(ENG_AUTO)/csrc/lfunction_core.c $(ENG_AUTO)/csrc/pcurvature.c
HR_SRCS     := $(ENG_HR)/csrc/siegel_sp4.c $(ENG_HR)/csrc/motivic_varieties.c $(ENG_HR)/csrc/katz_pcurvature.c $(ENG_HR)/csrc/reductive_arthur.c
FR_SRCS     := $(ENG_FR)/csrc/cy3_frobenius.c $(ENG_FR)/csrc/picard_fuchs_qd.c $(ENG_FR)/csrc/hyperbolic_3d.c $(ENG_FR)/csrc/resurgent_lfunc_qd.c
SA_SRCS     := $(ENG_SA)/csrc/modular_symbols.c $(ENG_SA)/csrc/kloosterman_hadamard.c $(ENG_SA)/csrc/siegel_deep_hecke.c $(ENG_SA)/csrc/maass_chaos_fast.c
ADELIC_SRCS := $(ENG_ADELIC)/csrc/adelic_brandt.c $(ENG_ADELIC)/csrc/adelic_buildings_qldpc.c $(ENG_ADELIC)/csrc/adelic_kloosterman_rs.c $(ENG_ADELIC)/csrc/adelic_galois_artin.c
LG_SRCS     := $(ENG_LG)/csrc/lg_nondual_maass.c $(ENG_LG)/csrc/lg_mock_jacobi.c $(ENG_LG)/csrc/lg_metaplectic_kl.c $(ENG_LG)/csrc/lg_sl3_sugra.c
QB_SRCS     := $(ENG_QB)/csrc/qb_nekrasov_sym.c $(ENG_QB)/csrc/qb_giant_graviton_rmt.c $(ENG_QB)/csrc/qb_exact_lfunc_qd.c $(ENG_QB)/csrc/qb_cft_lfunc.c

PROD_LIBS := \
	$(ENG_AUTO)/libgln_automorphic_core.dylib \
	$(ENG_HR)/libgln_higher_rank_core.dylib \
	$(ENG_FR)/libgln_frontier_core.dylib \
	$(ENG_SA)/libgln_specarith_core.dylib \
	$(ENG_ADELIC)/libgln_adelic_spectral_core.dylib \
	$(ENG_LG)/libgln_langlands_gravity_core.dylib \
	$(ENG_QB)/libgln_quantum_bootstrap_core.dylib

UBSAN_LIBS := \
	$(ENG_AUTO)/libgln_automorphic_core_ubsan.dylib \
	$(ENG_HR)/libgln_higher_rank_core_ubsan.dylib \
	$(ENG_FR)/libgln_frontier_core_ubsan.dylib \
	$(ENG_SA)/libgln_specarith_core_ubsan.dylib \
	$(ENG_ADELIC)/libgln_adelic_spectral_core_ubsan.dylib \
	$(ENG_LG)/libgln_langlands_gravity_core_ubsan.dylib \
	$(ENG_QB)/libgln_quantum_bootstrap_core_ubsan.dylib

.PHONY: all build ubsan verify errata reproduce figures integrity check clean

all: build

build: $(PROD_LIBS)
	@echo "All 7 strict IEEE-754 C11 production engines built cleanly (0 warnings, 0 errors)."

ubsan: $(UBSAN_LIBS)
	@echo "All 7 UBSan verification engines built cleanly (0 warnings, 0 errors)."

$(ENG_AUTO)/libgln_automorphic_core.dylib: $(AUTO_SRCS) $(ENG_AUTO)/csrc/common.h
	$(CC) $(CFLAGS_PROD) -I $(ENG_AUTO)/csrc $(AUTO_SRCS) -lm -o $@

$(ENG_HR)/libgln_higher_rank_core.dylib: $(HR_SRCS) $(ENG_HR)/csrc/common_hr.h
	$(CC) $(CFLAGS_PROD) -I $(ENG_HR)/csrc $(HR_SRCS) -lm -o $@

$(ENG_FR)/libgln_frontier_core.dylib: $(FR_SRCS) $(ENG_FR)/csrc/common_fr.h
	$(CC) $(CFLAGS_PROD) -DACCELERATE_NEW_LAPACK -I $(ENG_FR)/csrc $(FR_SRCS) -framework Accelerate -lm -o $@

$(ENG_SA)/libgln_specarith_core.dylib: $(SA_SRCS) $(ENG_SA)/csrc/common_sa.h
	$(CC) $(CFLAGS_PROD) -DACCELERATE_NEW_LAPACK -I $(ENG_SA)/csrc $(SA_SRCS) -framework Accelerate -lm -o $@

$(ENG_ADELIC)/libgln_adelic_spectral_core.dylib: $(ADELIC_SRCS) $(ENG_ADELIC)/csrc/adelic_common.h
	$(CC) $(CFLAGS_PROD) -I $(ENG_ADELIC)/csrc $(ADELIC_SRCS) -framework Accelerate -lm -o $@

$(ENG_LG)/libgln_langlands_gravity_core.dylib: $(LG_SRCS) $(ENG_LG)/csrc/lg_common.h $(ENG_LG)/csrc/lg_bf640.h
	$(CC) $(CFLAGS_PROD) -DACCELERATE_NEW_LAPACK -I $(ENG_LG)/csrc $(LG_SRCS) -framework Accelerate -lm -o $@

$(ENG_QB)/libgln_quantum_bootstrap_core.dylib: $(QB_SRCS) $(ENG_QB)/csrc/qb_common.h $(ENG_QB)/csrc/qb_qd212.h
	$(CC) $(CFLAGS_PROD) -DACCELERATE_NEW_LAPACK -I $(ENG_QB)/csrc $(QB_SRCS) -framework Accelerate -lm -o $@

$(ENG_AUTO)/libgln_automorphic_core_ubsan.dylib: $(AUTO_SRCS) $(ENG_AUTO)/csrc/common.h
	$(CC) $(CFLAGS_UBSAN) -I $(ENG_AUTO)/csrc $(AUTO_SRCS) -lm -o $@

$(ENG_HR)/libgln_higher_rank_core_ubsan.dylib: $(HR_SRCS) $(ENG_HR)/csrc/common_hr.h
	$(CC) $(CFLAGS_UBSAN) -I $(ENG_HR)/csrc $(HR_SRCS) -lm -o $@

$(ENG_FR)/libgln_frontier_core_ubsan.dylib: $(FR_SRCS) $(ENG_FR)/csrc/common_fr.h
	$(CC) $(CFLAGS_UBSAN) -DACCELERATE_NEW_LAPACK -I $(ENG_FR)/csrc $(FR_SRCS) -framework Accelerate -lm -o $@

$(ENG_SA)/libgln_specarith_core_ubsan.dylib: $(SA_SRCS) $(ENG_SA)/csrc/common_sa.h
	$(CC) $(CFLAGS_UBSAN) -DACCELERATE_NEW_LAPACK -I $(ENG_SA)/csrc $(SA_SRCS) -framework Accelerate -lm -o $@

$(ENG_ADELIC)/libgln_adelic_spectral_core_ubsan.dylib: $(ADELIC_SRCS) $(ENG_ADELIC)/csrc/adelic_common.h
	$(CC) $(CFLAGS_UBSAN) -I $(ENG_ADELIC)/csrc $(ADELIC_SRCS) -framework Accelerate -lm -o $@

$(ENG_LG)/libgln_langlands_gravity_core_ubsan.dylib: $(LG_SRCS) $(ENG_LG)/csrc/lg_common.h $(ENG_LG)/csrc/lg_bf640.h
	$(CC) $(CFLAGS_UBSAN) -DACCELERATE_NEW_LAPACK -I $(ENG_LG)/csrc $(LG_SRCS) -framework Accelerate -lm -o $@

$(ENG_QB)/libgln_quantum_bootstrap_core_ubsan.dylib: $(QB_SRCS) $(ENG_QB)/csrc/qb_common.h $(ENG_QB)/csrc/qb_qd212.h
	$(CC) $(CFLAGS_UBSAN) -DACCELERATE_NEW_LAPACK -I $(ENG_QB)/csrc $(QB_SRCS) -framework Accelerate -lm -o $@

verify: build
	PYTHONPATH=engines $(PYTHON) scripts/verify_all_engines.py

errata: build
	PYTHONPATH=engines $(PYTHON) scripts/verify_all_errata.py

reproduce: build
	PYTHONPATH=engines $(PYTHON) scripts/reproduce_headline_results.py

figures: build
	PYTHONPATH=engines $(PYTHON) scripts/generate_figures.py

integrity: build
	PYTHONPATH=engines $(PYTHON) scripts/check_publication_integrity.py

check: build verify errata reproduce figures integrity
	@echo "Complete build + 28-pillar verify + 16 errata + 26 headline demos + 22 figures + integrity audit PASSED."

clean:
	rm -rf $(PROD_LIBS) $(UBSAN_LIBS) engines/*/*.dSYM
	find engines scripts -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
