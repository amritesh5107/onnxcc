#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "onnxcc/operators/matmul.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace{

TEST(MatMul, Multiplies2x3By3x2) {
    // Make a node with its input shapes
    const Graph graph = TestGraphBuilder().add_node("MatMul", {"a", "b"}, {"c"}).build();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{{"a", TensorShape{{2, 3}}}, {"b", TensorShape{{3, 2}}}};
    const auto compiler = make_matmul_compiler();

    ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
    const auto out_shapes = compiler->infer_shape(node, graph, shapes);
    ASSERT_EQ(out_shapes.size(), 1u);
    EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2,2}));

    std::vector<float> a_values{1, 2, 3, 4, 5, 6};
    std::vector<float> b_values{7, 8, 9, 10, 11, 12};
    std::vector<float> c_values(4);
    TensorView a(reinterpret_cast<std::byte*>(a_values.data()), a_values.size() * sizeof(float), shapes.at("a"), DataType::FLOAT32);
    TensorView b(reinterpret_cast<std::byte*>(b_values.data()), b_values.size() * sizeof(float), shapes.at("b"), DataType::FLOAT32);
    TensorView c(reinterpret_cast<std::byte*>(c_values.data()), c_values.size() * sizeof(float), out_shapes[0], DataType::FLOAT32);

    // Run and compare
    std::vector<TensorView *> outputs{&c};
    compiler->compile(node, graph, shapes)->execute({&a, &b}, outputs);
    EXPECT_EQ(c_values, (std::vector<float>{58, 64, 139, 154}));
}

TEST(MatMul, RejectsMismatchedInnerDims) {
        const Graph graph = TestGraphBuilder().add_node("MatMul", {"a", "b"}, {"c"}).build();
        const TensorShapeMap shapes{{"a", TensorShape{{2, 3}}}, {"b", TensorShape{{4, 2}}}};
        const Status status = make_matmul_compiler()->validate(graph.nodes[0], graph, shapes);

        ASSERT_FALSE(status.ok());
        EXPECT_NE(status.message().find("[2, 3]"), std::string_view::npos);
        EXPECT_NE(status.message().find("[4, 2]"), std::string_view::npos);
    }

} // namespace
} // namespace onnxcc