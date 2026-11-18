
#include "mpi_utils.h"
#include <ctf.hpp>
#include <memory>

//wait
#include <chrono>
#include <thread>

using namespace CTF;


bool myStrCmp(const char* str1, const char* str2) {
  if (str1 == nullptr || str2 == nullptr) {
    return str1 == str2; // Handle null cases: both null = true, one null = false
  }

  while (*str1 != '\0' && *str2 != '\0') {
    if (*str1 != *str2) {
      return false; // Characters don't match
    }
    str1++;
    str2++;
  }

  return *str1 == *str2; // Check if both ended at the null terminator
}

// compute a single Jacobi iteration to get new x, elementwise: x_i <== d_i*(b_i-sum_j R_ij*x_j)
// solves Ax=b where R_ij=A_ij for i!=j, while R_ii=0, and d_i=1/A_ii
void jacobi_iter(Matrix<> & R, Vector<> & b, Vector<> & d, Vector<> &x){
  x["i"] = -R["ij"]*x["j"];
  x["i"] += b["i"];
  x["i"] *= d["i"];
}

int jacobi(int     n,
           World & dw){

  if (dw.rank == 0){
    printf("running jacobi method on random %d-by-%d sparse matrix\n",n,n);
  }

  std::cout << "sep:" << std::endl;
  Matrix<> spA(n, n, SP, dw, "spA");
  Matrix<> dnA(n, n, dw, "dnA");
  Vector<> b(n, dw);
  Vector<> c1(n, dw);
  Vector<> c2(n, dw);
  Vector<> res(n, dw);

  srand48(dw.rank);
  b.fill_random(0.0,1.0);
  c1.fill_random(0.0,1.0);
  c2["i"] = c1["i"];

  //make diagonally dominant matrix
  dnA.fill_random(0.0,1.0);
  spA["ij"] += dnA["ij"];
  //sparsify
  spA.sparsify(.5);
  spA["ii"] += 2.*n;
  dnA["ij"] = spA["ij"];

    int64_t  sz, * indices;
    double * values;
  dnA.get_local_data(&sz, &indices, &values);
  std::cout << "sep1 sz:" << sz << std::endl;

  Vector<> d(n, dw);
  d["i"] = spA["ii"];
  Transform<> inv([](double & d){ d=1./d; });
  inv(d["i"]);
  
  Matrix<> spR(n, n, SP, dw, "spR");
  Matrix<> dnR(n, n, dw, "dnR");
  spR["ij"] = spA["ij"];
  dnR["ij"] = dnA["ij"];
  spR["ii"] = 0;
  dnR["ii"] = 0;

/*  spR.print(); 
  dnR.print(); */
 
  //do up to 100 iterations
  double res_norm;
  int iter;
  for (iter=0; iter<100; iter++){
    jacobi_iter(dnR, b, d, c1);

    res["i"]  = b["i"];
    res["i"] -= dnA["ij"]*c1["j"];

    res_norm = res.norm2();
    if (res_norm < 1.E-4) break;
  }
  if (dw.rank == 0)
    printf("Completed %d iterations of Jacobi with dense matrix, residual F-norm is %E\n", iter, res_norm);

  for (iter=0; iter<100; iter++){
    jacobi_iter(spR, b, d, c2);

    res["i"]  = b["i"];
    res["i"] -= spA["ij"]*c2["j"];

    res_norm = res.norm2();
    if (res_norm < 1.E-4) break;
  }
  if (dw.rank == 0)
    printf("Completed %d iterations of Jacobi with sparse matrix, residual F-norm is %E\n", iter, res_norm);

  c2["i"] -= c1["i"];

  bool pass = c2.norm2() <= 1.E-6;

  if (dw.rank == 0){
    if (pass) 
      printf("{ Jacobi x[\"i\"] = (1./A[\"ii\"])*(b[\"j\"] - (A[\"ij\"]-A[\"ii\"])*x[\"j\"]) with sparse A } passed \n");
    else
      printf("{ Jacobi x[\"i\"] = (1./A[\"ii\"])*(b[\"j\"] - (A[\"ij\"]-A[\"ii\"])*x[\"j\"]) with sparse A } failed \n");
  }
  
  waitWorkersFinished();
  return pass;
} 



int* int64ToIntArray(const int64_t* input, size_t size) {
    if (input == nullptr || size == 0) {
        return nullptr; // Handle invalid input
    }

    int* output = new int[size]; 

    for (size_t i = 0; i < size; i++) {
        output[i] = static_cast<int>(input[i]);
    }

    return output;
}

char* int64_tArrayToCharArray(const int64_t* input, size_t size) {
    if (size == 0) {
        char* emptyStr = new char[1]; // Allocate space for null terminator
        emptyStr[0] = '\0';
        return emptyStr;
    }

    char* charArray = new char[size + 1]; // +1 for null terminator
    for (size_t i = 0; i < size; i++) {
        charArray[i] = static_cast<char>(input[i]);
    }
    charArray[size] = '\0'; // Null-terminate the string
    return charArray;
}

void printCTensor(Tensor<std::complex<double>>& tens, World& dw){
  int64_t  numel, * indices;
  std::complex<double> * values;
  tens.get_local_data(&numel, &indices, &values);
  if(dw.rank == 0) std::cout << "Printing tensor " << tens.get_name() << ":"<< std::endl;
  for (int i=0; i<numel; i++ ) std::cout << values[i] << std::endl;

  free(indices);
  delete[] values;
}

int initializeMPIandWorkerGroup(MPI_Group& new_group, MPI_Comm& new_comm, int& new_rank){
  int rank0, np;
  int initialized, finalized;

  std::cout << "worker mpi init" << std::endl;
  MPI_Initialized(&initialized);

  if (!initialized) {
  	MPI_Init(nullptr, nullptr);
  }
  MPI_Comm_rank(MPI_COMM_WORLD, &rank0);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  MPI_Group world_group;
  MPI_Comm_group(MPI_COMM_WORLD, &world_group);
  int ranks_to_exclude[] = {0}; // exclude ranks 0 and 2
  int num_ranks_to_exclude = 1;

  MPI_Group_excl(world_group, num_ranks_to_exclude, ranks_to_exclude, &new_group);

  MPI_Comm_create(MPI_COMM_WORLD, new_group, &new_comm);

  MPI_Comm_rank(new_comm, &new_rank);
  MPI_Comm_size(new_comm, &np);

  return 0;
}


int createTensor_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  // int64_t nmodes = mpiBroadcastInt();
  std::string uuid;
  int nmodes = -1;
  int64_t* extents = nullptr;
  int datatype_tapp;
  std::string name;
  std::complex<double> init_val;

  createTensor(uuid, nmodes, extents, datatype_tapp, name, init_val);

  int* extents_ = int64ToIntArray(extents, nmodes);

  //int shape[] = {NS,NS,NS,NS};
  int* shape = new int[nmodes];
  for (int i = 0; i < nmodes; ++i){
    shape[i] = NS;
  }
  //* Creates a distributed tensor initialized to zero
  switch (datatype_tapp) { // tapp_datatype
    case 1://TAPP_R64:
      {
        std::unique_ptr<Tensor<>> tens = std::make_unique<Tensor<>>(nmodes, extents_, shape, dw);
        if(!name.empty()) tens->set_name(name.c_str());
        if(init_val != 0.0) {
          *tens = init_val.real();
        }
        tensorR[uuid] = std::move(tens);
      }
      break;
    case 3://TAPP_C64:
      {
        // Ring< std::complex<double> > dring;
        std::unique_ptr<Tensor<std::complex<double>>> tens = std::make_unique<Tensor<std::complex<double>>>(nmodes, extents_, shape, dw); //, dring
        if(!name.empty()) tens->set_name(name.c_str());
        if(std::abs(init_val) != 0.0) {
          *tens = init_val;
        }
        tensorC[uuid] = std::move(tens);

        /*std::unique_ptr<Tensor<>> tensr = std::make_unique<Tensor<>>(nmodes, extents_, shape, dw);
        if(init_val != 0.0) {
          *tensr = init_val.real();
        }
        tensorR[uuid+std::string("_r")] = std::move(tensr);

        std::unique_ptr<Tensor<>> tensi = std::make_unique<Tensor<>>(nmodes, extents_, shape, dw);
        if(init_val != 0.0) {
          *tensi = init_val.imag();
        }
        tensorR[uuid+std::string("_i")] = std::move(tensi);*/
        
      }
      break;
  }

  delete[] extents;
  delete[] extents_;
  delete[] shape;

  waitWorkersFinished();
  return 0;
}

int initializeTensor_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  int datatype_tapp;
  std::string uuid;
  std::complex<double> init_val;

  initializeTensor(uuid, init_val);
  
  if(tensorR.find(uuid) != tensorR.end()) datatype_tapp = 1;
  else if(tensorC.find(uuid) != tensorC.end()) datatype_tapp = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << uuid<< std::endl;
    exit(404);
  }

  switch (datatype_tapp) { // tapp_datatype
    case 1://TAPP_R64:
      *tensorR[uuid] = init_val.real();
      break;
    case 3://TAPP_C64:
      *tensorC[uuid] = init_val;
      break;
  }

  waitWorkersFinished();
  return 0;
}

int distributeArrayData(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC, bool gather){
  std::string uuid;
  int datatype_tapp;
  
  if(gather){
    gatherDistributedArrayDataPart1(uuid);
  }
  else{
    distributeArrayDataPart1(uuid);
  }

  if(tensorR.find(uuid) != tensorR.end()) datatype_tapp = 1;
  else if(tensorC.find(uuid) != tensorC.end()) datatype_tapp = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << uuid<< std::endl;
    exit(404);
  }

  int np;
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int64_t  numel, * indices;
  double * valuesR;
  std::complex<double> * valuesC;
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  if(datatype_tapp == 1){
      tensorR[uuid]->get_local_data(&numel, &indices, &valuesR);
  }
  else if(datatype_tapp == 3){
      /*if(myStrCmp(tensorC[uuid]->get_name(), "NLYO04")){ //test, remove!
        std::cout << "get_local_data. name: " << tensorC[uuid]->get_name() << " uuid: " << uuid << std::endl;
        std::cout << "lens:";
        for (int i =0; i<tensorC[uuid]->order; i++) std::cout << " " << tensorC[uuid]->lens[i];
        std::cout  << std::endl;
      	
      	int64_t num_ = 1687345968LL;
        std::cout << "will try: " << num_<< std::endl;
           std::complex<double> * valuesC2 = new std::complex<double>[num_];
           if(valuesC2 != nullptr)
             std::cout << "allocated the big thing: " << num_<< std::endl;
           else
             std::cout << "fail!! ...  "<<  std::endl;
           valuesC2[1687345965LL] = 1.0;
             std::cout << "valuesC2 the big thing: " << valuesC2[1687345965LL]<< std::endl;

      }*/

      tensorC[uuid]->get_local_data(&numel, &indices, &valuesC);
  } 
  waitWorkersFinished();
  
  if(datatype_tapp == 1){
      double* full_dat;

      if(gather) {
        gatherDistributedArrayDataPart2(full_dat, numel, indices, valuesR, datatype_tapp);
      }
      else {
        distributeArrayDataPart2(full_dat, numel, indices, valuesR, datatype_tapp);
        tensorR[uuid]->write(numel, indices, valuesR);
      }
  }
  else if(datatype_tapp == 3){
      std::complex<double>* full_dat;

      if(gather) {
        gatherDistributedArrayDataPart2(full_dat, numel, indices, valuesC, datatype_tapp);
      }
      else {
        distributeArrayDataPart2(full_dat, numel, indices, valuesC, datatype_tapp);
        tensorC[uuid]->write(numel, indices, valuesC);
        
        /*int64_t  numelr, * indicesr;
        double * valuesr;
        tensorR[uuid+std::string("_r")]->get_local_data(&numelr, &indicesr, &valuesr);
        if(numel != numelr) {
          std::cout << "ERROR: numel != numelr " << std::endl;
          exit(404);
        }
        for(int64_t i = 0; i<numel; i++) valuesr[i] = valuesC[i].real(); 
        tensorR[uuid+std::string("_r")]->write(numelr, indicesr, valuesr);

        int64_t  numeli, * indicesi;
        double * valuesi;
        tensorR[uuid+std::string("_i")]->get_local_data(&numeli, &indicesi, &valuesi);
        if(numel != numeli) {
          std::cout << "ERROR: numel != numeli " << std::endl;
          exit(404);
        }
        for(int64_t i = 0; i<numel; i++) valuesi[i] = valuesC[i].imag(); 
        tensorR[uuid+std::string("_i")]->write(numeli, indicesi, valuesi); */
      }
      // for(int i=0;i<numel;i++) std::cout << "Aw " << valuesC[i] << std::endl;
      /* if(dw.rank == 0){
        if(gather) std::cout << "gather " ;
        else std::cout << "distribute " ;
      }
      printCTensor(*(tensorC[uuid]), dw); */
  } 

  free(indices);
  if(datatype_tapp == 1) delete[] valuesR;
  else if(datatype_tapp == 3) delete[] valuesC;

  waitWorkersFinished();
  return 0;
}

int copyTensor_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  int datatype_dest, datatype_src;
  std::string dest, src;

  copyTensor(dest, src);

  if(tensorR.find(dest) != tensorR.end()) datatype_dest = 1;
  else if(tensorC.find(dest) != tensorC.end()) datatype_dest = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << dest << std::endl;
    exit(404);
  }
  if(tensorR.find(src) != tensorR.end()) datatype_src = 1;
  else if(tensorC.find(src) != tensorC.end()) datatype_src = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << src << std::endl;
    exit(404);
  }
  if (datatype_dest != datatype_src){
    std::cout << "ERROR: Copied tensors cannot have different datatypes. " << std::endl;
    exit(403);
  }

  switch (datatype_src) { // tapp_datatype
    case 1://TAPP_R64:
      *tensorR[dest] = *tensorR[src];
      break;
    case 3://TAPP_C64:
      *tensorC[dest] = *tensorC[src];
      break;
  }

  waitWorkersFinished();
  return 0;
}

int reshapeTensor_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  int datatype_dest, datatype_src;
  std::string dest, src;

  int nmodes = -1;
  int64_t* extents = nullptr;

  reshapeTensor(dest, src, nmodes, extents);
  int* extents_ = int64ToIntArray(extents, nmodes);

  if(tensorR.find(dest) != tensorR.end()) datatype_dest = 1;
  else if(tensorC.find(dest) != tensorC.end()) datatype_dest = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << dest << std::endl;
    exit(404);
  }
  if(tensorR.find(src) != tensorR.end()) datatype_src = 1;
  else if(tensorC.find(src) != tensorC.end()) datatype_src = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << src << std::endl;
    exit(404);
  }
  if (datatype_dest != datatype_src){
    std::cout << "ERROR: Copied tensors cannot have different datatypes. " << std::endl;
    exit(403);
  }


  switch (datatype_src) { // tapp_datatype
    case 1://TAPP_R64:
      *tensorR[dest] = (*tensorR[src]).reshape(nmodes, extents_);
      break;
    case 3://TAPP_C64:
      *tensorC[dest] = (*tensorC[src]).reshape(nmodes, extents_);
      break;
  }

  delete[] extents;
  delete[] extents_;
  waitWorkersFinished();
  return 0;
}

int tensorSetName_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  int datatype_tapp;
  std::string uuid;
  std::string name;

  tensorSetName(uuid, name);

  if(tensorR.find(uuid) != tensorR.end()) datatype_tapp = 1;
  else if(tensorC.find(uuid) != tensorC.end()) datatype_tapp = 3; 
  else {
    std::cout << "ERROR: Tensor not found. uuid: " << uuid<< std::endl;
    exit(404);
  }

  switch (datatype_tapp) { // tapp_datatype
    case 1://TAPP_R64:
      tensorR[uuid]->set_name(name.c_str());
      break;
    case 3://TAPP_C64:
      tensorC[uuid]->set_name(name.c_str());
      break;
  }

  waitWorkersFinished();
  return 0;
}

int destructTensor_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  // int64_t nmodes = mpiBroadcastInt();
  std::string uuid;
  int datatype;

  destructTensor(uuid);

  if(tensorR.find(uuid) != tensorR.end()) datatype = 1;
  else if(tensorC.find(uuid) != tensorC.end()) datatype = 3; 
  else { std::cout << "ERROR: Attempting to destruct nonexisting tensor. uuid: " << uuid << std::endl; exit(404); }
  
  if(datatype == 1){
    tensorR[uuid]->free_self();
    tensorR.erase(uuid);
  }
  else if(datatype == 3){
    tensorC[uuid]->free_self();
    tensorC.erase(uuid);
  } 

  waitWorkersFinished();
  return 0;
}

// Divide a tensor elementwise by a diagonal sum (see TAPP_divide_by_diagonal_sum):
//   T(p_1..p_n) <- T(p_1..p_n) / ( shift + sum_m weights[m] * vecs[vec_of_mode[m]][p_m] )
template <typename T>
static void divideByDiagonalSumT(World& dw, Tensor<T>& tens, int datatype_tapp,
                                 const std::vector<int64_t>& vec_len, const std::vector<int>& vec_of_mode){
  int nvec  = (int)vec_len.size();
  int nmode = (int)vec_of_mode.size();

  // receive the vectors, the weights and the shift from rank 0
  std::vector<std::vector<T>> vecs(nvec);
  std::vector<void*> vec_ptrs(nvec);
  for(int v = 0; v < nvec; v++){
    vecs[v].resize(vec_len[v]);
    vec_ptrs[v] = vecs[v].data();
  }
  std::vector<T> weights(nmode);
  T shift;
  waitWorkersFinished();
  divideByDiagonalSumPart2(datatype_tapp, vec_len, nmode, vec_ptrs.data(), weights.data(), &shift);

  // one index letter per tensor index
  const std::string letters = "abcdefghijklmnopqrstuvwxyz";
  std::string idx_ = letters.substr(0, nmode);
  const char * idx = idx_.c_str();

  // denom = shift + sum_m weights[m] * vec_m(p_m), with vec_m distributed as a 1-index tensor
  Tensor<T> denom(tens);
  denom = shift;
  int shape[1] = {NS};
  for(int m = 0; m < nmode; m++){
    const std::vector<T>& vec = vecs[vec_of_mode[m]];
    int64_t len[1] = {(int64_t)vec.size()};
    Tensor<T> vm(1, len, shape, dw);
    int64_t numel, * indices;
    T * values;
    vm.get_local_data(&numel, &indices, &values);
    for(int64_t e = 0; e < numel; e++) values[e] = weights[m] * vec[indices[e]];
    vm.write(numel, indices, values);
    free(indices);
    delete[] values;

    std::string l = idx_.substr(m, 1);
    denom[idx] += vm[l.c_str()];
    vm.free_self();
  }
  Transform<T> div([](T & b){ b = T(1.0) / b; });
  div(denom[idx]);
  tens[idx] = tens[idx] * denom[idx];
  denom.free_self();
}

int divideByDiagonalSum_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  std::string uuid;
  int datatype_tapp = 0;
  std::vector<int64_t> vec_len;
  std::vector<int> vec_of_mode;

  divideByDiagonalSumPart1(uuid, datatype_tapp, vec_len, vec_of_mode);

  int order = 0;
  const int64_t * lens = nullptr;
  if(datatype_tapp == 1 && tensorR.find(uuid) != tensorR.end()) {
    order = tensorR[uuid]->order;
    lens  = tensorR[uuid]->lens;
  }
  else if(datatype_tapp == 3 && tensorC.find(uuid) != tensorC.end()) {
    order = tensorC[uuid]->order;
    lens  = tensorC[uuid]->lens;
  }
  else { std::cout << "ERROR: divideByDiagonalSum on a nonexisting tensor or unsupported data type. uuid: " << uuid << std::endl; exit(404); }

  // rank 0 checks this already; check again so that a wrong call fails here with a
  // clear message instead of producing wrong numbers
  if((int)vec_of_mode.size() != order || order > 26) {
    std::cout << "ERROR: divideByDiagonalSum: " << vec_of_mode.size() << " indices given for a tensor of order " << order << std::endl;
    exit(406);
  }
  std::string map_str;
  for(int m = 0; m < order; m++){
    int v = vec_of_mode[m];
    if(v < 0 || v >= (int)vec_len.size() || vec_len[v] != lens[m]) {
      std::cout << "ERROR: divideByDiagonalSum: index " << m << " (extent " << lens[m]
                << ") uses vector " << v << ", which does not exist or has another length" << std::endl;
      exit(406);
    }
    map_str += std::to_string(v);
  }

  if(dw.rank == 0)
    std::cout << "Using divideByDiagonalSum. vector of each index: " << map_str << std::endl;

  if(datatype_tapp == 1) divideByDiagonalSumT(dw, *tensorR[uuid], datatype_tapp, vec_len, vec_of_mode);
  else                   divideByDiagonalSumT(dw, *tensorC[uuid], datatype_tapp, vec_len, vec_of_mode);

  waitWorkersFinished();
  return 0;
}

CTF::Tensor<std::complex<double>> conj_(CTF::Tensor<std::complex<double>> & A){
  CTF::Tensor<std::complex<double>> B(A);
  B["i"] = CTF::Function<std::complex<double>>([](std::complex<double> a){ return std::conj(a); })(A["i"]);
  return B;
}

void conj_helper(CTF::Tensor<std::complex<double>> & A, CTF::Tensor<std::complex<double>> & B) {
    char str[A.order];
    for(int i=0;i<A.order;i++) {
      str[i] = 'a' + i;
    }
    B[str] = CTF::Function<std::complex<double>,std::complex<double>>([](std::complex<double> a){ return std::complex<double>(a.real(), -a.imag()); })(A[str]);
  }

int executeProduct_(World& dw, std::map<std::string, std::unique_ptr<Tensor<>>>& tensorR, std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>>& tensorC){
  std::string uuid_A, uuid_B, uuid_C, uuid_D;
  int nmode_A, nmode_B, nmode_C, nmode_D;
  int64_t * idx_A_ = nullptr, * idx_B_ = nullptr, * idx_C_ = nullptr, * idx_D_ = nullptr;
  int op_A, op_B, op_C, op_D;
  std::complex<double> alpha, beta;

  executeProduct(uuid_A, nmode_A, idx_A_, op_A, uuid_B, nmode_B, idx_B_, op_B, uuid_C, nmode_C, idx_C_, op_C, uuid_D, nmode_D, idx_D_, op_D, alpha, beta);
  
  int datatype_A, datatype_B, datatype_C, datatype_D;
  if(tensorR.find(uuid_A) != tensorR.end()) datatype_A = 1;
  else if(tensorC.find(uuid_A) != tensorC.end()) datatype_A = 3; 
  else { std::cout << "ERROR: Tensor not found. uuid: " << uuid_A << std::endl; exit(404); }
  if(tensorR.find(uuid_B) != tensorR.end()) datatype_B = 1;
  else if(tensorC.find(uuid_B) != tensorC.end()) datatype_B = 3; 
  else { std::cout << "ERROR: Tensor not found. uuid: " << uuid_B << std::endl; exit(404); }
  if(tensorR.find(uuid_C) != tensorR.end()) datatype_C = 1;
  else if(tensorC.find(uuid_C) != tensorC.end()) datatype_C = 3; 
  else { std::cout << "ERROR: Tensor not found. uuid: " << uuid_C << std::endl; exit(404); }
  if(tensorR.find(uuid_D) != tensorR.end()) datatype_D = 1;
  else if(tensorC.find(uuid_D) != tensorC.end()) datatype_D = 3; 
  else { std::cout << "ERROR: Tensor not found. uuid: " << uuid_D << std::endl; exit(404); }
  
  if(!(datatype_A == datatype_B && datatype_A == datatype_C && datatype_A == datatype_D)){ 
    std::cout << "ERROR: executeProduct with tensor datatypes different is possible, but not implemented in the interface."  << std::endl; 
    exit(407); 
  }

  char* idx_A = int64_tArrayToCharArray(idx_A_, nmode_A);
  char* idx_B = int64_tArrayToCharArray(idx_B_, nmode_B);
  char* idx_C = int64_tArrayToCharArray(idx_C_, nmode_C);
  char* idx_D = int64_tArrayToCharArray(idx_D_, nmode_D);

  //if(dw.rank == 0)
  //  std::cout << "contract: D[" << idx_D << "] = " << alpha << " A[" << idx_A << "]*B[" << idx_B << "] + " << beta << " C[" << idx_C << "]" << std::endl;
  
  double alpha_ = alpha.real();
  double beta_ = beta.real();
  double alphai = alpha.imag();
  double betai = beta.imag();
  if(datatype_D == 1){

    if(uuid_C != uuid_D){
      (*(tensorR[uuid_D]))[idx_D] = (*(tensorR[uuid_C]))[idx_C]; 
    }
    tensorR[uuid_D]->contract(alpha_,  *(tensorR[uuid_A]), idx_A, *(tensorR[uuid_B]), idx_B, beta_, idx_D);
  } 
  else if(datatype_D == 3){
    if(uuid_C != uuid_D && op_C==0){
      (*(tensorC[uuid_D]))[idx_D] = (*(tensorC[uuid_C]))[idx_C]; 
    }
    else if(op_C==1){
      CTF::Tensor<std::complex<double>> conjT(*(tensorC[uuid_C]));
      conj_helper(*(tensorC[uuid_C]), conjT); 
      (*(tensorC[uuid_D]))[idx_D] = conjT[idx_C]; 
    }

    //B["i"] = CTF::Function<std::complex<double>>([](std::complex<double> a){ return std::conj(a); })((*(tensorC[uuid_A]))["i"]);

    if(op_A==0 && op_B==0){
      tensorC[uuid_D]->contract(alpha, *(tensorC[uuid_A]), idx_A, *(tensorC[uuid_B]), idx_B, beta, idx_D);
    }
    else if(op_A==1 && op_B==0){
      CTF::Tensor<std::complex<double>> conjT(*(tensorC[uuid_A]));
      conj_helper(*(tensorC[uuid_A]), conjT); 
      tensorC[uuid_D]->contract(alpha, conjT, idx_A, *(tensorC[uuid_B]), idx_B, beta, idx_D);
    }
    else if(op_A==0 && op_B==1){
      CTF::Tensor<std::complex<double>> conjT(*(tensorC[uuid_B]));
      conj_helper(*(tensorC[uuid_B]), conjT); 
      tensorC[uuid_D]->contract(alpha, *(tensorC[uuid_A]), idx_A, conjT, idx_B, beta, idx_D);
    }
    else if(op_A==1 && op_B==1){
      CTF::Tensor<std::complex<double>> conjT(*(tensorC[uuid_A]));
      conj_helper(*(tensorC[uuid_A]), conjT); 
      CTF::Tensor<std::complex<double>> conjT2(*(tensorC[uuid_B]));
      conj_helper(*(tensorC[uuid_B]), conjT2); 

      tensorC[uuid_D]->contract(alpha, conjT, idx_A, conjT2, idx_B, beta, idx_D);
    }

	if(op_D==1){
      CTF::Tensor<std::complex<double>> conjT(*(tensorC[uuid_D]));
      conj_helper(*(tensorC[uuid_D]), conjT); 
      (*(tensorC[uuid_D]))[idx_D] = conjT[idx_D]; 
    }


  //test
/*
  int64_t* extentso = new int64_t[4];
  extentso[0] = 154LL;
  extentso[1] = 154LL;
  extentso[2] = 154LL;
  extentso[3] = 154LL;
  int* shape = new int[4];
  shape[0] = NS;
  shape[1] = NS;
  shape[2] = NS;
  shape[3] = NS;

				std::this_thread::sleep_for(std::chrono::seconds(5));
      std::cout << "get_local_data.x.  "  << std::endl;
        Tensor<std::complex<double>> eps_occ_t = Tensor<std::complex<double>>(4, extentso, shape, dw);
        eps_occ_t.set_name("eps_occ_tX");
      std::cout << "lens:";
      for (int i =0; i<eps_occ_t.order; i++) std::cout << " " << eps_occ_t.lens[i];
        int64_t  numelo, * indiceso;
        std::complex<double> * valueso;
        eps_occ_t.get_local_data(&numelo, &indiceso, &valueso);
      std::cout << "suceeded. numel: " << numelo<< std::endl;
*/
      //end test	


  //} 
  //else if(datatype_D == 3){
    /* if(uuid_C != uuid_D){
      (*(tensorR[uuid_D+std::string("_r")]))[idx_D] = beta_ * (*(tensorR[uuid_C+std::string("_r")]))[idx_C] - betai * (*(tensorR[uuid_C+std::string("_i")]))[idx_C]; 
      (*(tensorR[uuid_D+std::string("_i")]))[idx_D] = beta_ * (*(tensorR[uuid_C+std::string("_i")]))[idx_C] + betai * (*(tensorR[uuid_C+std::string("_r")]))[idx_C]; 
    }
    
    tensorR[uuid_D+std::string("_r")]->contract(alpha_,  *(tensorR[uuid_A+std::string("_r")]), idx_A, *(tensorR[uuid_B+std::string("_r")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_i")]->contract(alpha_,  *(tensorR[uuid_A+std::string("_r")]), idx_A, *(tensorR[uuid_B+std::string("_i")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_i")]->contract(alpha_,  *(tensorR[uuid_A+std::string("_i")]), idx_A, *(tensorR[uuid_B+std::string("_r")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_r")]->contract(-alpha_,  *(tensorR[uuid_A+std::string("_i")]), idx_A, *(tensorR[uuid_B+std::string("_i")]), idx_B, 1.0, idx_D);

    tensorR[uuid_D+std::string("_i")]->contract(alphai,  *(tensorR[uuid_A+std::string("_r")]), idx_A, *(tensorR[uuid_B+std::string("_r")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_r")]->contract(-alphai,  *(tensorR[uuid_A+std::string("_r")]), idx_A, *(tensorR[uuid_B+std::string("_i")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_r")]->contract(-alphai,  *(tensorR[uuid_A+std::string("_i")]), idx_A, *(tensorR[uuid_B+std::string("_r")]), idx_B, 1.0, idx_D);
    tensorR[uuid_D+std::string("_i")]->contract(-alphai,  *(tensorR[uuid_A+std::string("_i")]), idx_A, *(tensorR[uuid_B+std::string("_i")]), idx_B, 1.0, idx_D);

    int64_t  numel, * indices;
    std::complex<double> * values;
    tensorC[uuid_D]->get_local_data(&numel, &indices, &values);
    int64_t  numelr, * indicesr;
    double * valuesr;
    // *tensorR[uuid_D+std::string("_r")] = 1.0;
    tensorR[uuid_D+std::string("_r")]->get_local_data(&numelr, &indicesr, &valuesr);
    int64_t  numeli, * indicesi;
    double * valuesi;
    tensorR[uuid_D+std::string("_i")]->get_local_data(&numeli, &indicesi, &valuesi);
    // for(int64_t i = 0; i<numel; i++) values[i] = std::complex<double>(valuesr[i], valuesi[i]); 
    // tensorC[uuid_D]->write(numel, indices, values);
    for(int64_t i = 0; i<numel; i++) if (std::abs(values[i] - std::complex<double>(valuesr[i], valuesi[i])) > 0.000005){
      std::cout << "Difference: " << values[i] << " " << std::complex<double>(valuesr[i], valuesi[i])  << std::endl;
      exit(431);
    }
    */ 
  } 
  
  delete[] idx_A;
  delete[] idx_B;
  delete[] idx_C;
  delete[] idx_D;

  waitWorkersFinished();
  return 0;
}

int main(int argc, char ** argv){

  MPI_Group new_group;
  MPI_Comm new_comm;
  int new_rank;
  initializeMPIandWorkerGroup(new_group, new_comm, new_rank);

  { 
    // printf("got to dw \n");
  	int  in_num = 1;
  	char ** input_str = new char*[in_num];
    input_str[0] = new char[1] {'\0'};

    World dw0(in_num, input_str);
    World dw(new_comm, in_num, input_str); // communicator excluding rank 0 (master)

		delete[] input_str[0];
		delete[] input_str;

    std::map<std::string, std::unique_ptr<Tensor<>>> tensorR;
    std::map<std::string, std::unique_ptr<Tensor<std::complex<double>>>> tensorC;
    
    bool run = true; 
    while(run){
      std::string message;
      mpiBroadcastString(message);
      
      int ierr = -1;
      if(message == "doJacobi"){
        ierr = (int)(!jacobi(1000, dw));
      }
      else if(message == "createTensor"){
        ierr = createTensor_(dw, tensorR, tensorC);
      }
      else if(message == "initializeTensor"){
        ierr = initializeTensor_(dw, tensorR, tensorC);
      }
      else if(message == "distributeArrayData"){
        ierr = distributeArrayData(dw, tensorR, tensorC, false);
      }
      else if(message == "executeProduct"){
        ierr = executeProduct_(dw, tensorR, tensorC);
      }
      else if(message == "gatherDistributedArrayData"){
        ierr = distributeArrayData(dw, tensorR, tensorC, true);
      }
      else if(message == "tensorSetName"){
        ierr = tensorSetName_(dw, tensorR, tensorC);
      }
      else if(message == "copyTensor"){
        ierr = copyTensor_(dw, tensorR, tensorC);
      }
      else if(message == "reshapeTensor"){
        ierr = reshapeTensor_(dw, tensorR, tensorC);
      }
      else if(message == "destructTensor"){
        ierr = destructTensor_(dw, tensorR, tensorC);
      }
      else if(message == "divideByDiagonalSum"){
        ierr = divideByDiagonalSum_(dw, tensorR, tensorC);
      }
      else if(message == "initializeWorker"){
        run = true;
        waitWorkersFinished();
        ierr = 0;
      }
      else if(message == "stopWorker"){
        run = false;
        waitWorkersFinished();
        ierr = 0;
      }
      else{
        std::cout << "ERROR: worker recieved uknown message: " << message << std::endl;
        exit(500);
      } 
      assert((ierr == 0));

    }
  }
  MPI_Group_free(&new_group);
  MPI_Comm_free(&new_comm);
  int finalized;
  MPI_Finalized(&finalized);
  if(!finalized){
    MPI_Finalize();
  }
  return 0;
}

