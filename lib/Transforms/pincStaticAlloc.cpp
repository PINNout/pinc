#include "pinc/pincPasses.h"
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Rewrite/FrozenRewritePatternSet.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::pinc {
#define GEN_PASS_DEF_PINCSTATICALLOC
#include "pinc/pincPasses.h.inc"

namespace {
class PincAllocRewriter : public OpRewritePattern<memref::AllocOp> {
public:
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter &r) const final {
    auto memrefOperand = dyn_cast<MemRefType>(op.getType());
    if (!memrefOperand)
      return r.notifyMatchFailure(op, "operand is not MemRef type");
    if (!op.getType().hasStaticShape())
      return r.notifyMatchFailure(op, "result is not a static shape");

    auto module = op->getParentOfType<ModuleOp>();
    if (!module)
      return r.notifyMatchFailure(op, "operation is not in a module");

    // create a unique name for the static memory allocation
    std::string name;
    for (int i{};; ++i) {
      name = "alloc" + std::to_string(i);
      if (!module.lookupSymbol(name))
        break;
    }

    // create static allocation at module level
    {
      auto insertionGuard = OpBuilder::InsertionGuard(r);
      r.setInsertionPointToStart(module.getBody());
      memref::GlobalOp::create(r, op.getLoc(), r.getStringAttr(name),
                               r.getStringAttr("private"), memrefOperand,
                               r.getUnitAttr(), false, IntegerAttr{});
    }

    r.replaceOpWithNewOp<memref::GetGlobalOp>(op, memrefOperand, name);
    return success();
  };
};

class PincDeallocRewriter : public OpRewritePattern<memref::DeallocOp> {
public:
  using OpRewritePattern<memref::DeallocOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::DeallocOp op,
                                PatternRewriter &r) const final {
    if (!op.getMemref().getDefiningOp<memref::GetGlobalOp>())
      return failure();
    r.eraseOp(op);
    return success();
  };
};

class PincStaticAlloc : public impl::PincStaticAllocBase<PincStaticAlloc> {
public:
  using impl::PincStaticAllocBase<PincStaticAlloc>::PincStaticAllocBase;
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<PincAllocRewriter>(&getContext());
    patterns.add<PincDeallocRewriter>(&getContext());
    FrozenRewritePatternSet patternSet(std::move(patterns));
    if (failed(applyPatternsGreedily(getOperation(), patternSet)))
      signalPassFailure();
  };
};
} // namespace
} // namespace mlir::pinc
