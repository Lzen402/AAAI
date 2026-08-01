#include <FalconnLite.h>

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <sstream>

namespace python {

namespace py = pybind11;

PYBIND11_MODULE(FalconnLite, m) { // Must be the same name with class Dbscan
    py::class_<FalconnLite>(m, "FalconnLite")
        .def(py::init<const int&, const int&>(),  py::arg("n_points"), py::arg("n_features"))
        .def("set_params", &FalconnLite::set_params,
            py::arg("n_proj") = 1024,
            py::arg("iProbe") = 5, py::arg("top_m") = 50, py::arg("qProbe") = 5,
            py::arg("distance") = "Cosine",
            py::arg("ker_n_features") = 1024, py::arg("ker_sigma") = 1.0,
//            py::arg("ker_intervalSampling") = 0.4,
            py::arg("verbose") = false, py::arg("n_threads") = -1, py::arg("seed") = -1
//            py::arg("output") = ""
        )

        //.def_readonly("matrix_kNN", &FalconnLite::matrix_kNN) // must be def_readonly

        .def("set_iProbe", &FalconnLite::set_iProbe, py::arg("iProbe"))
        .def("set_qProbe", &FalconnLite::set_qProbe, py::arg("qProbe"))
        .def("set_top_m", &FalconnLite::set_top_m, py::arg("top_m"))
        .def("set_threads", &FalconnLite::set_threads, py::arg("n_threads"))

        .def("clear", &FalconnLite::clear)
        .def_readwrite("centering", &FalconnLite::centering, "Set centering, default is False.")

        //FalconnLite
        .def("bucket_sampling", &FalconnLite::bucket_sampling, py::arg("X"), py::arg("topK"))
        .def("coll_counting", &FalconnLite::coll_counting, py::arg("X"), py::arg("topK"), py::arg("n_repeats"))
        .def("dist_estimating", &FalconnLite::dist_estimating, py::arg("X"), py::arg("topK"), py::arg("n_repeats"))
        .def("approx_kNN", &FalconnLite::approx_kNN, py::arg("X"), py::arg("topK"), py::arg("n_repeats"))
        .def("approx_join", &FalconnLite::approx_join, py::arg("X"), py::arg("topK"), py::arg("n_repeats"))
        ;

} // namespace FalconnLite
} // namespace python
