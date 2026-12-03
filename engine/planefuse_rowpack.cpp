#include <algorithm>
#include <cstdint>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

py::tuple pack_rows(const py::list& rows, py::ssize_t width, py::ssize_t query_count) {
    const auto grid = static_cast<py::ssize_t>(rows.size());
    py::array_t<int64_t> slots(query_count);
    py::array_t<int32_t> queries(std::vector<py::ssize_t>{grid, 16});
    py::array_t<int32_t> keys(std::vector<py::ssize_t>{grid, width, 3});
    py::array_t<int32_t> bounds(std::vector<py::ssize_t>{query_count, 2});
    py::array_t<int32_t> counts(grid);
    auto* slot_data = slots.mutable_data();
    auto* query_data = queries.mutable_data();
    auto* key_data = keys.mutable_data();
    auto* bound_data = bounds.mutable_data();
    auto* count_data = counts.mutable_data();

    py::ssize_t row_index = 0;
    py::ssize_t query_index = 0;
    for (const auto row : rows) {
        const auto parts = py::reinterpret_borrow<py::tuple>(row);
        const auto nodes = py::reinterpret_borrow<py::list>(parts[0]);
        const auto writes = py::reinterpret_borrow<py::list>(parts[1]);
        const auto reads = py::reinterpret_borrow<py::list>(parts[2]);
        const auto offsets = py::reinterpret_borrow<py::list>(parts[3]);
        const auto nodes_in_row = static_cast<py::ssize_t>(nodes.size());
        const auto reads_in_row = static_cast<py::ssize_t>(reads.size());
        if (nodes_in_row > 16 || nodes_in_row + query_index > query_count || reads_in_row > width ||
            writes.size() != nodes.size() || offsets.size() != nodes.size()) {
            throw py::value_error("Invalid row bounds for PlaneFuse packing");
        }
        auto* row_queries = query_data + row_index * 16;
        for (py::ssize_t index = 0; index < nodes_in_row; ++index, ++query_index) {
            const auto node = nodes[index];
            const auto offset = offsets[index].cast<int32_t>();
            row_queries[index] = static_cast<int32_t>(query_index);
            slot_data[query_index] = writes[index].cast<int64_t>();
            bound_data[2 * query_index] = node.attr("order").cast<int32_t>() + offset;
            bound_data[2 * query_index + 1] = node.attr("end").cast<int32_t>() + offset;
        }
        std::fill(row_queries + nodes_in_row, row_queries + 16, -1);
        auto* row_keys = key_data + row_index * width * 3;
        auto* key_end = row_keys;
        for (const auto entry : reads) {
            const auto triple = py::reinterpret_borrow<py::tuple>(entry);
            for (const auto value : triple) {
                *key_end++ = value.cast<int32_t>();
            }
        }
        std::fill(key_end, row_keys + width * 3, 0);
        count_data[row_index++] = static_cast<int32_t>(reads_in_row);
    }
    if (query_index != query_count) {
        throw py::value_error("Wrong query count for PlaneFuse packing");
    }
    return py::make_tuple(slots, queries, keys, bounds, counts);
}

PYBIND11_MODULE(planefuse_rowpack_native, module) {
    module.def("pack_rows", &pack_rows);
}
