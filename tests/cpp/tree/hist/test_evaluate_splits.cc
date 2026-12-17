/**
 * Copyright 2021-2026, XGBoost Contributors
 */
#include "../test_evaluate_splits.h"

#include <gtest/gtest.h>
#include <xgboost/base.h>        // for Args, GradientPairPrecise
#include <xgboost/context.h>     // for Context
#include <xgboost/data.h>        // for FeatureType, MetaInfo
#include <xgboost/tree_model.h>  // for RegTree

#include <initializer_list>  // for initializer_list
#include <memory>            // for make_shared, make_unique
#include <numeric>           // for accumulate, iota
#include <string>            // for to_string
#include <tuple>             // for make_tuple

#include "../../../../src/common/random.h"              // for ColumnSampler
#include "../../../../src/tree/hist/evaluate_splits.h"  // for HistEvaluator
#include "../../../../src/tree/hist/hist_param.h"       // for HistMakerTrainParam
#include "../../../../src/tree/tree_view.h"             // for ScalarTreeView
#include "../../helpers.h"  // for SimpleLCG, SimpleRealUniformDistribution

namespace xgboost::tree {
void TestPartitionBasedSplit::SetUp() {
  param_.UpdateAllowUnknown(
      Args{{"min_child_weight", "0"}, {"reg_lambda", "0"}, {"max_cat_to_onehot", "1"}});
  sorted_idx_.resize(n_bins_);
  std::iota(sorted_idx_.begin(), sorted_idx_.end(), 0);

  info_.num_col_ = 1;
  cuts_ = common::HistogramCuts{1};

  cuts_.SetCategorical(true, n_bins_);
  auto &h_cuts = cuts_.cut_ptrs_.HostVector();
  h_cuts[0] = 0;
  h_cuts[1] = n_bins_;
  auto &h_vals = cuts_.cut_values_.HostVector();
  h_vals.resize(n_bins_);
  std::iota(h_vals.begin(), h_vals.end(), 0.0);

  Context ctx;
  HistMakerTrainParam hist_param;
  hist_.Reset(cuts_.TotalBins(), hist_param.MaxCachedHistNodes(ctx.Device(), cuts_.TotalBins()));
  hist_.AllocateHistograms({0});
  auto node_hist = hist_[0];

  SimpleLCG lcg;
  SimpleRealUniformDistribution<double> grad_dist{-4.0, 4.0};
  SimpleRealUniformDistribution<double> hess_dist{0.0, 4.0};

  for (auto &e : node_hist) {
    e = GradientPairPrecise{grad_dist(&lcg), hess_dist(&lcg)};
    total_gpair_ += e;
  }

  auto enumerate = [this, n_feat = info_.num_col_](common::GHistRow hist,
                                                   GradientPairPrecise parent_sum) {
    int32_t best_thresh = -1;
    float best_score{-std::numeric_limits<float>::infinity()};
    TreeEvaluator evaluator{param_, static_cast<bst_feature_t>(n_feat), DeviceOrd::CPU(), 1u};
    auto tree_evaluator = evaluator.GetEvaluator();
    GradientPairPrecise left_sum;
    auto parent_gain = tree_evaluator.CalcGain(0, param_, GradStats{total_gpair_});
    for (size_t i = 0; i < hist.size() - 1; ++i) {
      left_sum += hist[i];
      auto right_sum = parent_sum - left_sum;
      auto gain =
          tree_evaluator.CalcSplitGain(param_, 0, 0, GradStats{left_sum}, GradStats{right_sum}) -
          parent_gain;
      if (gain > best_score) {
        best_score = gain;
        best_thresh = i;
      }
    }
    return std::make_tuple(best_thresh, best_score);
  };

  // enumerate all possible partitions to find the optimal split
  do {
    std::vector<GradientPairPrecise> sorted_hist(node_hist.size());
    for (size_t i = 0; i < sorted_hist.size(); ++i) {
      sorted_hist[i] = node_hist[sorted_idx_[i]];
    }
    auto [thresh, score] = enumerate({sorted_hist}, total_gpair_);
    if (score > best_score_) {
      best_score_ = score;
    }
  } while (std::next_permutation(sorted_idx_.begin(), sorted_idx_.end()));
}

TEST_F(TestPartitionBasedSplit, CPUHist) {
  Context ctx;
  // check the evaluator is returning the optimal split
  std::vector<FeatureType> ft{FeatureType::kCategorical};
  auto sampler = std::make_shared<common::ColumnSampler>();
  HistEvaluator evaluator{&ctx, &param_, info_, sampler};
  evaluator.InitRoot(GradStats{total_gpair_});
  std::vector<CPUExpandEntry> entries(1);
  evaluator.EvaluateSplits(hist_, cuts_, {ft}, &entries);
  ASSERT_FLOAT_EQ(entries[0].split.loss_chg, best_score_);
}

TEST_F(TestPartitionBasedSplit, CPUHistCatOrderTree) {
  Context ctx;
  param_.UpdateAllowUnknown(Args{{"cat_order", "tree"}});
  std::vector<FeatureType> ft{FeatureType::kCategorical};
  auto sampler = std::make_shared<common::ColumnSampler>();
  HistEvaluator evaluator{&ctx, &param_, info_, sampler};
  evaluator.InitRoot(GradStats{total_gpair_});
  std::vector<CPUExpandEntry> entries(1);
  evaluator.EvaluateSplits(hist_, cuts_, {ft}, &entries);
  // The order is computed with the root node, so it's the same as the per-node one.
  ASSERT_FLOAT_EQ(entries[0].split.loss_chg, best_score_);

  // Evaluate a child node with a different histogram. The candidates should be limited to
  // the partitions that are contiguous in the order of the root.
  hist_.AllocateHistograms({1});
  auto root_hist = hist_[0];
  auto child_hist = hist_[1];
  SimpleLCG lcg;
  lcg.Seed(7);
  SimpleRealUniformDistribution<double> grad_dist{-4.0, 4.0};
  SimpleRealUniformDistribution<double> hess_dist{0.5, 4.0};
  GradientPairPrecise child_sum;
  for (auto &e : child_hist) {
    e = GradientPairPrecise{grad_dist(&lcg), hess_dist(&lcg)};
    child_sum += e;
  }
  CPUExpandEntry split_root{0, 0};
  split_root.split.loss_chg = 1.0f;
  split_root.split.left_sum = {child_sum};
  split_root.split.right_sum = {total_gpair_ - child_sum};
  RegTree tree;
  evaluator.ApplyTreeSplit(split_root, &tree);

  std::vector<CPUExpandEntry> child_entries{CPUExpandEntry{tree[0].LeftChild(), 1}};
  ASSERT_EQ(child_entries.front().nid, 1);
  evaluator.EvaluateSplits(hist_, cuts_, {ft}, &child_entries);

  // Enumerate the prefixes of the root order using the statistics of the child.
  TreeEvaluator tree_evaluator{param_, 1, DeviceOrd::CPU(), 1u};
  auto eval = tree_evaluator.GetEvaluator();
  std::vector<std::size_t> root_order(n_bins_);
  std::iota(root_order.begin(), root_order.end(), 0);
  std::stable_sort(root_order.begin(), root_order.end(), [&](std::size_t l, std::size_t r) {
    return eval.CalcWeightCat(param_, root_hist[l]) < eval.CalcWeightCat(param_, root_hist[r]);
  });
  auto parent_gain = eval.CalcGain(1, param_, GradStats{child_sum});
  float best_child_score = -std::numeric_limits<float>::infinity();
  GradientPairPrecise prefix;
  for (std::size_t i = 0; i + 1 < n_bins_; ++i) {
    prefix += child_hist[root_order[i]];
    auto rest = child_sum - prefix;
    auto score = eval.CalcSplitGain(param_, 1, 0, GradStats{prefix}, GradStats{rest}) - parent_gain;
    best_child_score = std::max(best_child_score, score);
  }
  ASSERT_TRUE(child_entries.front().split.is_cat);
  ASSERT_NEAR(child_entries.front().split.loss_chg, best_child_score, 1e-5);
}

TEST_F(TestPartitionBasedSplit, CPUHistCatOrderTreeNoRoot) {
  Context ctx;
  param_.UpdateAllowUnknown(Args{{"cat_order", "tree"}});
  std::vector<FeatureType> ft{FeatureType::kCategorical};
  auto sampler = std::make_shared<common::ColumnSampler>();
  HistEvaluator evaluator{&ctx, &param_, info_, sampler};
  evaluator.InitRoot(GradStats{total_gpair_});

  hist_.AllocateHistograms({1});
  CPUExpandEntry split_root{0, 0};
  split_root.split.left_sum = {
      GradientPairPrecise{total_gpair_.GetGrad() / 2, total_gpair_.GetHess() / 2}};
  split_root.split.right_sum = split_root.split.left_sum;
  RegTree tree;
  evaluator.ApplyTreeSplit(split_root, &tree);

  // No order is available since the root is never evaluated.
  std::vector<CPUExpandEntry> entries{CPUExpandEntry{1, 1}};
  ASSERT_THROW(evaluator.EvaluateSplits(hist_, cuts_, {ft}, &entries), dmlc::Error);
}

TEST_F(TestPartitionBasedSplit, CPUHistCatRegLambda) {
  Context ctx;
  auto root_hist = hist_[0];
  param_.UpdateAllowUnknown(Args{{"cat_reg_lambda", "1e6"}});

  // As cat_reg_lambda grows, CalcWeightCat's sort key (-grad / (hess + cat_reg_lambda))
  // converges to ascending order by -sum_grad, i.e. descending sum_grad, since the
  // hessian's contribution to the denominator becomes negligible next to it. This is
  // verified independently of the partition search below.
  TreeEvaluator te{param_, 1, DeviceOrd::CPU(), 1u};
  auto eval = te.GetEvaluator();

  std::vector<std::size_t> lambda_order(n_bins_), grad_order(n_bins_);
  std::iota(lambda_order.begin(), lambda_order.end(), 0);
  std::iota(grad_order.begin(), grad_order.end(), 0);
  std::stable_sort(lambda_order.begin(), lambda_order.end(), [&](std::size_t l, std::size_t r) {
    return eval.CalcWeightCat(param_, root_hist[l]) < eval.CalcWeightCat(param_, root_hist[r]);
  });
  std::stable_sort(grad_order.begin(), grad_order.end(), [&](std::size_t l, std::size_t r) {
    return root_hist[l].GetGrad() > root_hist[r].GetGrad();
  });
  ASSERT_EQ(lambda_order, grad_order);

  // Integration check: EvaluateSplits with the large cat_reg_lambda finds the best prefix
  // of the grad-only order above, independently computable from the fixture's histogram.
  std::vector<FeatureType> ft{FeatureType::kCategorical};
  auto sampler = std::make_shared<common::ColumnSampler>();
  HistEvaluator evaluator{&ctx, &param_, info_, sampler};
  evaluator.InitRoot(GradStats{total_gpair_});
  std::vector<CPUExpandEntry> entries(1);
  evaluator.EvaluateSplits(hist_, cuts_, {ft}, &entries);

  auto parent_gain = eval.CalcGain(0, param_, GradStats{total_gpair_});
  float expected_score = -std::numeric_limits<float>::infinity();
  GradientPairPrecise prefix;
  for (std::size_t i = 0; i + 1 < n_bins_; ++i) {
    prefix += root_hist[grad_order[i]];
    auto rest = total_gpair_ - prefix;
    auto score = eval.CalcSplitGain(param_, 0, 0, GradStats{prefix}, GradStats{rest}) - parent_gain;
    expected_score = std::max(expected_score, score);
  }
  ASSERT_TRUE(entries.front().split.is_cat);
  ASSERT_NEAR(entries.front().split.loss_chg, expected_score, 1e-4);
}

template <bst_target_t split_targets, bst_target_t targets = split_targets>
struct EvaluatorTestCase {
  static constexpr bst_target_t kSplitTargets = split_targets;
  static constexpr bst_target_t kTargets = targets;
};

template <typename TestCase>
class TestHistEvaluator : public ::testing::Test {
 protected:
  static constexpr auto kSplitTargets = TestCase::kSplitTargets;
  static constexpr auto kTargets = TestCase::kTargets;
  static constexpr bool kScalarTree = kTargets == 1;
  Context ctx_;
  TrainParam param_;
  common::HistogramCuts cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
  std::vector<FeatureType> ft_{FeatureType::kCategorical};
  std::unique_ptr<HistEvaluator> evaluator_;
  std::vector<CPUExpandEntry> entries_;
  linalg::Vector<float> weight_{{kSplitTargets}, DeviceOrd::CPU()};
  float root_hess_{0.0f};

  // A single histogram/missing sum is repeated across targets; otherwise use each target's data.
  // hist_data is target-major
  auto const &Evaluate(std::vector<std::vector<GradientPairPrecise>> const &hist_data,
                       std::vector<GradientPairPrecise> const &missing = {}, Args args = {}) {
    param_.UpdateAllowUnknown(Args{{"min_child_weight", "0"},
                                   {"reg_lambda", "0"},
                                   {"reg_alpha", "0"},
                                   {"max_delta_step", "0"},
                                   {"max_cat_to_onehot", "1"},
                                   {"max_cat_threshold", "64"}});
    param_.UpdateAllowUnknown(args);
    MetaInfo info;
    info.num_col_ = ft_.size();
    auto sampler = std::make_shared<common::ColumnSampler>();
    evaluator_ = std::make_unique<HistEvaluator>(&ctx_, info, &param_, kSplitTargets, sampler);
    std::vector<BoundedHistCollection> hist(kSplitTargets);
    std::vector<BoundedHistCollection const *> ptrs;
    linalg::Vector<GradientPairPrecise> parent({kSplitTargets}, ctx_.Device());
    root_hess_ = 0.0f;
    for (bst_target_t t = 0; t < kSplitTargets; ++t) {
      auto const &bins = hist_data.at(hist_data.size() == 1 ? 0 : t);
      CHECK_EQ(bins.size(), cuts_.TotalBins());
      hist[t].Reset(cuts_.TotalBins(), 2);
      hist[t].AllocateHistograms({0});
      std::copy(bins.begin(), bins.end(), hist[t][0].begin());
      ptrs.push_back(&hist[t]);
      auto sum = missing.empty() ? GradientPairPrecise{} : missing.at(missing.size() == 1 ? 0 : t);
      parent(t) = std::accumulate(bins.begin(), bins.begin() + cuts_.Ptrs()[1], sum);
      root_hess_ += parent(t).GetHess();
    }
    entries_.assign(1, CPUExpandEntry{0, 0});
    weight_ = evaluator_->InitRoot(parent.HostView());
    for (bst_target_t t = 0; t < kSplitTargets; ++t) {
      EXPECT_FLOAT_EQ(weight_(t), CalcWeight(param_, parent(t)));
    }
    evaluator_->EvaluateSplits(ptrs, cuts_, ft_, &entries_);
    EXPECT_EQ(sampler->GetFeatureSet(&ctx_, 0)->Size(), ft_.size());
    return entries_.front().split;
  }

  void CheckCategories(std::initializer_list<bool> expected) {
    auto const &split = entries_.front().split;
    ASSERT_TRUE(split.is_cat);
    common::KCatBitField bits{split.cat_bits};
    bst_cat_t cat = 0;
    for (bool selected : expected) {
      EXPECT_EQ(bits.Check(cat++), selected);
    }
  }

  void CheckApply() {
    RegTree tree{kTargets, static_cast<bst_feature_t>(ft_.size())};
    if constexpr (kScalarTree) {
      tree.SetRoot(weight_(0), root_hess_);
    } else {
      tree.SetRoot(weight_.HostView(), root_hess_);
    }
    evaluator_->ApplyTreeSplit(entries_.front(), &tree);
    EXPECT_EQ(tree.NumTargets(), kTargets);
    if constexpr (!kScalarTree) {
      EXPECT_EQ(tree.GetMultiTargetTree()->NumSplitTargets(), kSplitTargets);
    }
    // Projected leaves are finalized by the updater using full gradients.
    if constexpr (kSplitTargets == kTargets) {
      tree.FinalizeLeaves(param_.learning_rate);
    }
    auto view = [&] {
      if constexpr (kScalarTree) {
        return ScalarTreeView{&tree};
      } else {
        return tree.HostMtView();
      }
    }();
    // Check that the resulting tree is consistent with the generated split entry.
    auto const &split = entries_.front().split;
    ASSERT_EQ(view.Size(), 3);
    EXPECT_EQ(view.SplitIndex(0), split.SplitIndex());
    EXPECT_EQ(view.DefaultLeft(0), split.DefaultLeft());
    EXPECT_EQ(view.SplitType(0),
              split.is_cat ? FeatureType::kCategorical : FeatureType::kNumerical);
    EXPECT_EQ(view.NodeCats(0).size(), split.cat_bits.size());
    for (auto child : {view.LeftChild(0), view.RightChild(0)}) {
      auto const &sum = child == view.LeftChild(0) ? split.left_sum : split.right_sum;
      double hess = 0.0;
      for (bst_target_t t = 0; t < kSplitTargets; ++t) {
        auto stats = sum.at(t);
        hess += stats.GetHess();
        if constexpr (kSplitTargets == kTargets) {
          auto weight = [&] {
            if constexpr (kScalarTree) {
              return view.LeafValue(child);
            } else {
              return view.LeafValue(child)(t);
            }
          }();
          EXPECT_NEAR(weight, CalcWeight(param_, stats) * param_.learning_rate, kRtEps);
        }
      }
      EXPECT_FLOAT_EQ(view.SumHess(child), hess);
    }
  }
};

using HistEvaluatorCases =
    ::testing::Types<EvaluatorTestCase<1>,
                     EvaluatorTestCase<1, 2>,  // one projected gradient, two outputs
                     EvaluatorTestCase<2>>;
TYPED_TEST_SUITE(TestHistEvaluator, HistEvaluatorCases);

TYPED_TEST(TestHistEvaluator, Numeric) {
  for (auto threads : {1, 4}) {
    this->ctx_.nthread = threads;
    this->ft_ = {FeatureType::kNumerical, FeatureType::kNumerical};
    this->cuts_ = MakeCutsForTest({0.5, 1.0, 2.0, 3.0}, {0, 2, 4}, DeviceOrd::CPU());
    auto const &split = this->Evaluate({{{-0.5, 0.5}, {2.0, 0.5}, {0.5, 0.5}, {1.0, 0.5}}});
    EXPECT_FLOAT_EQ(split.loss_chg, 6.25f * this->kSplitTargets);
    EXPECT_EQ(split.SplitIndex(), 0);
    EXPECT_EQ(split.split_value, 0.5f);
    this->CheckApply();

    this->ft_.resize(1);
    this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
    for (auto missing : {-3.0, 3.0}) {
      auto const &split = this->Evaluate({{{-2.0, 1.0}, {0.0, 1.0}, {2.0, 1.0}}}, {{missing, 1.0}});
      EXPECT_FLOAT_EQ(split.loss_chg, 12.25f * this->kSplitTargets);
      EXPECT_EQ(split.DefaultLeft(), missing < 0.0);
      EXPECT_FALSE(split.is_cat);
      EXPECT_EQ(split.split_value, missing < 0.0 ? 0.0f : 1.0f);
      for (bst_target_t t = 0; t < this->kSplitTargets; ++t) {
        EXPECT_EQ(split.left_sum.at(t), GradientPairPrecise(missing < 0.0 ? -5.0 : -2.0, 2.0));
        EXPECT_EQ(split.right_sum.at(t), GradientPairPrecise(missing < 0.0 ? 2.0 : 5.0, 2.0));
      }
    }
  }
}

TYPED_TEST(TestHistEvaluator, NumericEmptyBins) {
  this->ft_ = {FeatureType::kNumerical};
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0, 4.0}, {0, 5}, DeviceOrd::CPU());
  for (auto missing : {-3.0, 3.0}) {
    auto const &split = this->Evaluate(
        {{{0.0, 0.0}, {-2.0, 1.0}, {0.0, 0.0}, {2.0, 1.0}, {0.0, 0.0}}}, {{missing, 1.0}});
    EXPECT_FLOAT_EQ(split.loss_chg, 13.5f * this->kSplitTargets);
    EXPECT_EQ(split.DefaultLeft(), missing < 0.0);
    EXPECT_EQ(split.split_value, missing < 0.0 ? 2.0f : 1.0f);
    this->CheckApply();
  }

  // Leading and trailing empty bins must not move a split isolating missing values.
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0}, {0, 4}, DeviceOrd::CPU());
  for (bool leading_empty : {true, false}) {
    std::vector<GradientPairPrecise> bins{{0.0, 0.0}, {-1.0, 1.0}, {0.0, 0.0}, {-1.0, 1.0}};
    if (!leading_empty) {
      std::reverse(bins.begin(), bins.end());
    }
    auto const &split = this->Evaluate({bins}, {{4.0, 1.0}});
    EXPECT_NEAR(split.loss_chg, (50.0f / 3.0f) * this->kSplitTargets, kRtEps);
    EXPECT_FALSE(split.DefaultLeft());
    EXPECT_EQ(split.split_value, leading_empty ? 3.0f : 2.0f);
    this->CheckApply();
  }
}

TYPED_TEST(TestHistEvaluator, OneHot) {
  for (auto missing : {-3.0, 3.0}) {
    auto const &split = this->Evaluate({{{1.0, 1.0}, {-2.0, 1.0}, {1.0, 1.0}}}, {{missing, 1.0}},
                                       {{"max_cat_to_onehot", "4"}});
    // Isolate category 1, grouping the missing gradient with the same sign.
    EXPECT_FLOAT_EQ(split.loss_chg, (missing < 0.0 ? 12.25f : 10.083333f) * this->kSplitTargets);
    EXPECT_EQ(split.DefaultLeft(), missing > 0.0);
    this->CheckCategories({false, true, false});
  }
  auto const &split = this->Evaluate(
      {{{1.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}}, {{0.5, 0.5}, {1.0, 0.5}, {-0.5, 0.5}}}, {},
      {{"max_cat_to_onehot", "4"},
       {"reg_alpha", "0.1"},
       {"reg_lambda", "1"},
       {"max_delta_step", "0.25"}});
  EXPECT_NEAR(split.loss_chg, this->kSplitTargets == 1 ? 0.3875f : 0.45f, kRtEps);
  EXPECT_EQ(split.split_value, 1.0f);
  this->CheckCategories({false, true, false});
  this->CheckApply();

  // For two categories, one-hot and partition scans find the same split gain.
  this->cuts_ = MakeCutsForTest({0.0, 1.0}, {0, 2}, DeviceOrd::CPU());
  auto onehot = this->Evaluate({{{2.0, 1.0}, {1.0, 1.0}}}, {}, {{"max_cat_to_onehot", "4"}});
  auto const &partition = this->Evaluate({{{2.0, 1.0}, {1.0, 1.0}}});
  EXPECT_EQ(onehot.loss_chg, partition.loss_chg);
}

TYPED_TEST(TestHistEvaluator, PartitionMissing) {
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0}, {0, 4}, DeviceOrd::CPU());
  auto const &split =
      this->Evaluate({{{0.5, 0.5}, {0.5, 0.5}, {1.0, 1.0}, {1.0, 1.0}}}, {{-2.0, 3.0}});
  EXPECT_NEAR(split.loss_chg, 2.97619f * this->kSplitTargets, kRtEps * this->kSplitTargets);
  EXPECT_FALSE(split.DefaultLeft());
  EXPECT_TRUE(std::isnan(split.split_value));
  this->CheckCategories({true, false, false, false});
  for (bst_target_t t = 0; t < this->kSplitTargets; ++t) {
    EXPECT_EQ(split.left_sum.at(t), GradientPairPrecise(2.5, 2.5));
    EXPECT_EQ(split.right_sum.at(t), GradientPairPrecise(-1.5, 3.5));
  }
  this->CheckApply();

  // Only the second target benefits from this partition, with missing values on the right.
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
  auto const &mixed = this->Evaluate(
      {{{-3.0, 1.0}, {-3.0, 1.0}, {-3.0, 1.0}}, {{-3.0, 1.0}, {-3.0, 1.0}, {-2.0, 1.0}}},
      {{-3.0, 1.0}, {-2.0, 1.0}});
  EXPECT_FLOAT_EQ(mixed.loss_chg, this->kSplitTargets - 1);
  if constexpr (TestFixture::kSplitTargets > 1) {
    EXPECT_FALSE(mixed.DefaultLeft());
    this->CheckCategories({false, false, true});
    EXPECT_EQ(mixed.right_sum.at(0), GradientPairPrecise(-6.0, 2.0));
    EXPECT_EQ(mixed.right_sum.at(1), GradientPairPrecise(-4.0, 2.0));
    this->CheckApply();
  }
}

TYPED_TEST(TestHistEvaluator, PartitionCatOrderTree) {
  // The order is computed with the root node, so it's the same as the per-node one.
  std::vector<std::vector<GradientPairPrecise>> const hist{{{-3.0, 1.0}, {-3.0, 1.0}, {-1.0, 1.0}},
                                                           {{-3.0, 1.0}, {-3.0, 1.0}, {-2.0, 1.0}}};
  std::vector<GradientPairPrecise> const missing{{-3.0, 1.0}, {-2.0, 1.0}};
  auto per_node = this->Evaluate(hist, missing);
  auto const &per_tree = this->Evaluate(hist, missing, {{"cat_order", "tree"}});
  ASSERT_TRUE(per_tree.is_cat);
  EXPECT_GT(per_tree.loss_chg, 0.0f);
  EXPECT_EQ(per_tree.loss_chg, per_node.loss_chg);
  EXPECT_EQ(per_tree.DefaultLeft(), per_node.DefaultLeft());
  EXPECT_EQ(per_tree.cat_bits, per_node.cat_bits);
  for (bst_target_t t = 0; t < this->kSplitTargets; ++t) {
    EXPECT_EQ(per_tree.left_sum.at(t), per_node.left_sum.at(t));
    EXPECT_EQ(per_tree.right_sum.at(t), per_node.right_sum.at(t));
  }
  this->CheckApply();
}

TYPED_TEST(TestHistEvaluator, PartitionParentWeight) {
  // Shift all category gradients to give the parent a positive, zero, or negative weight.
  for (auto offset : {-2.0, 0.0, 2.0}) {
    auto const &split =
        this->Evaluate({{{1.0 + offset, 1.0}, {-2.0 + offset, 1.0}, {1.0 + offset, 1.0}}});
    if (offset == 0.0 && this->kSplitTargets > 1) {
      // With multiple targets the zero projection still preserves bin order.
      EXPECT_FLOAT_EQ(split.loss_chg, 1.5f * this->kSplitTargets);
      this->CheckCategories({true, false, false});
    } else {
      // Isolate category 1; the child orientation can differ.
      EXPECT_FLOAT_EQ(split.loss_chg, 6.0f * this->kSplitTargets);
      common::KCatBitField bits{split.cat_bits};
      EXPECT_EQ(bits.Check(0), bits.Check(2));
      EXPECT_NE(bits.Check(0), bits.Check(1));
    }
  }
}

TYPED_TEST(TestHistEvaluator, PartitionUnregularizedOrder) {
  // -G/H sorts the categories as (1, 2, 0). Sorting by -G/(H + lambda) gives (2, 1, 0) and
  // misses isolating category 1: 2^2/(3+2) + 5^2/(2+2) - 7^2/(5+2) = 0.05.
  auto const &split =
      this->Evaluate({{{-4.0, 1.0}, {-2.0, 3.0}, {-1.0, 1.0}}}, {}, {{"reg_lambda", "2"}});
  EXPECT_NEAR(split.loss_chg, 0.05f * this->kSplitTargets, kRtEps);
  this->CheckCategories({false, true, false});
}

TYPED_TEST(TestHistEvaluator, PartitionCatRegLambda) {
  // -G/H sorts the categories as (2, 0, 1), and the best split isolates category 1:
  // 3^2/0.25 + 4^2/2 - 7^2/2.25. With a large cat_reg_lambda, the order approaches the one
  // of -G, which is (2, 1, 0). Category 1 can no longer be isolated and the best split is
  // 0 + 7^2/1.25 - 7^2/2.25. The gain itself is not regularized.
  std::vector<std::vector<GradientPairPrecise>> const hist{{{-4.0, 1.0}, {-3.0, 0.25}, {0.0, 1.0}}};
  auto const &baseline = this->Evaluate(hist);
  EXPECT_NEAR(baseline.loss_chg, 22.222222f * this->kSplitTargets, 1e-4);
  this->CheckCategories({true, false, true});
  auto const &smoothed = this->Evaluate(hist, {}, {{"cat_reg_lambda", "1000"}});
  EXPECT_NEAR(smoothed.loss_chg, 17.422222f * this->kSplitTargets, 1e-4);
  this->CheckCategories({false, false, true});
  this->CheckApply();
}
}  // namespace xgboost::tree
