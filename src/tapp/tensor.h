#ifndef TAPP_TENSOR_H_
#define TAPP_TENSOR_H_

#include <stdint.h>

#include "util.h"
#include "error.h"
#include "datatype.h"

typedef intptr_t TAPP_tensor_info;

/*
 * TODO: what are the required error conditions? What is explicitly allowed (esp. regarding strides)?
 */

/*
 * Niklas: Is there a reason to allow negative extents?
 *         Should it be error checked or just disallowed by
 *         using unsigned values? Same with nmode.
 */ 

TAPP_EXPORT TAPP_error TAPP_create_tensor_info(TAPP_tensor_info* info,
                                               TAPP_datatype type,
                                               int nmode,
                                               const int64_t* extents,
                                               const int64_t* strides);

TAPP_EXPORT TAPP_error TAPP_create_tensor(TAPP_tensor_info* info,
                                   TAPP_datatype type,
                                   int nmode,
                                   const int64_t* extents,
                                   const int64_t* strides, void* init_val);

TAPP_EXPORT TAPP_error TAPP_initialize_tensor(TAPP_tensor_info info, void* init_val);

TAPP_EXPORT TAPP_error TAPP_destroy_tensor_info(TAPP_tensor_info info);

TAPP_EXPORT int TAPP_get_nmodes(TAPP_tensor_info info);

TAPP_EXPORT TAPP_error TAPP_set_nmodes(TAPP_tensor_info info,
                                       int nmodes);

TAPP_EXPORT void TAPP_get_extents(TAPP_tensor_info info,
                                  int64_t* extents);

TAPP_EXPORT TAPP_error TAPP_set_extents(TAPP_tensor_info info,
                                        const int64_t* extents);

TAPP_EXPORT void TAPP_get_strides(TAPP_tensor_info info,
                                  int64_t* strides);

TAPP_EXPORT TAPP_error TAPP_set_strides(TAPP_tensor_info info,
                                        const int64_t* strides);

TAPP_EXPORT int TAPP_get_uuid_len(TAPP_tensor_info info);

TAPP_EXPORT TAPP_error TAPP_get_uuid(TAPP_tensor_info info,
                      char * uuid, const int uuid_len);

TAPP_EXPORT TAPP_datatype TAPP_get_datatype(TAPP_tensor_info info);

TAPP_EXPORT TAPP_error TAPP_broadcast_tensor_body_data(TAPP_tensor_info info, void* data);

TAPP_EXPORT TAPP_error TAPP_gather_tensor_body_data(TAPP_tensor_info info, void* data);

TAPP_EXPORT TAPP_error TAPP_tensor_set_name(TAPP_tensor_info info,
                      const int64_t* name, const int name_len);

TAPP_EXPORT TAPP_error TAPP_copy_tensor(TAPP_tensor_info dest, TAPP_tensor_info src);

/*
 * Divide a tensor elementwise by a diagonal sum ("inverse of a diagonal Kronecker sum"):
 *
 *   T(p_1,...,p_n) <- T(p_1,...,p_n) / ( shift + sum_m weights[m] * vecs[vec_of_mode[m]][p_m] )
 *
 * nvec          number of distinct vectors
 * vec_len[v]    length of vector v
 * vecs[v]       pointer to vector v, in the data type of T
 * vec_of_mode[m] for each index m of T (0 <= m < nmode): which vector it uses (0 <= v < nvec);
 *               vec_len[vec_of_mode[m]] must equal the extent of index m
 * weights[m]    for each index m of T: its weight, nmode values in the data type of T
 * shift         one value in the data type of T
 *
 * T != NULL: the operation is applied to the data at T, laid out as described by info
 *            (local reference implementation, any of F32, F64, C32, C64).
 * T == NULL: the operation is applied to the distributed copy of the tensor (CTF back end;
 *            F64 and C64).
 *
 * Example (coupled-cluster amplitudes t(a,b,i,j) / (e_i + e_j - e_a - e_b)):
 *   nvec = 2, vecs = {e_occ, e_vir}, vec_of_mode = {1,1,0,0}, weights = {-1,-1,+1,+1}, shift = 0.
 * Other uses: Jacobi preconditioning, tensor Sylvester equations with diagonal coefficients.
 */
TAPP_EXPORT TAPP_error TAPP_divide_by_diagonal_sum(TAPP_tensor_info info, void* T,
                                 int nvec, const int64_t* vec_len, const void** vecs,
                                 const int* vec_of_mode, const void* weights, const void* shift);

/*
 * Deprecated, specific to coupled cluster: divide by orbital-energy denominators
 * (sum of occupied minus sum of virtual orbital energies, plus eps_ijk) on the distributed copy.
 * The occupied/virtual role of each index is inferred for even orders only, as
 * T(a,b,...,i,j,...) or, if the last extent is not n_occ, as L(i,j,...,a,b,...);
 * returns error 40 for odd orders. Implemented with TAPP_divide_by_diagonal_sum,
 * which new code should use.
 */
TAPP_EXPORT TAPP_error TAPP_scale_with_denominators(TAPP_tensor_info info,
                                 const int n_occ, const int n_vir, void* eps_occ, void* eps_vir, void* eps_ijk);

TAPP_EXPORT TAPP_error TAPP_reshape_tensor(TAPP_tensor_info dest, TAPP_tensor_info src, int nmode, int64_t* dimensions);

#endif /* TAPP_TENSOR_H_ */
