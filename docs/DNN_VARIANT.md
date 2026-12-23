# Variant: POST-FFT DNN
Copy of ~/oaiOS (4x OTA, HEAD a0fb28fdba + its uncommitted edits) taken 2026-10-14.
Build dir (cmake_targets/ran_build) and stray untracked files were not copied.
DNN input: per-RE FFT output of each oversampling branch (equalised), hook at nr_dlsch_llr().
