#include <stddef.h>

extern int q4_iqdot_pair_width;
extern int q4_decode_team_size;
void q4_iq2_row_pair(int n, float *out, const void *weights, size_t stride, const void *activation);
