#pragma once

#include <bit>
#include <limits>
#include <stdexcept>

namespace fusionrt::detail {

template<class Size>
Size checked_align_up(Size offset, Size alignment) {
    if (!std::has_single_bit(alignment)) throw std::invalid_argument("Invalid arena alignment");
    const Size mask = alignment - 1;
    const Size padding = (alignment - (offset & mask)) & mask;
    if (padding > std::numeric_limits<Size>::max() - offset)
        throw std::overflow_error("Arena alignment overflow");
    return offset + padding;
}

// A mark remains live until its scope ends or its allocation range is discarded.
// Marks are linked newest-first, so rewind only visits the marks it invalidates.
template<class Size>
class ArenaMarks {
public:
    class Scope;
    class Mark {
    public:
        ~Mark() { if (owner_) owner_->unlink(*this); }
        Mark(const Mark&) = delete;
        Mark& operator=(const Mark&) = delete;
        bool operator==(const Mark& other) const {
            return owner_ && owner_ == other.owner_ && offset_ == other.offset_;
        }

    private:
        friend class ArenaMarks;
        friend class Scope;
        Mark(const ArenaMarks& owner, Size offset)
            : owner_(&owner), offset_(offset), older_(owner.latest_) {
            if (older_) older_->newer_ = this;
            owner.latest_ = this;
        }
        mutable const ArenaMarks* owner_;
        Size offset_;
        mutable Mark* older_;
        mutable Mark* newer_ = nullptr;
    };

    class Scope {
    public:
        ~Scope() { rewind(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

        void rewind() noexcept {
            if (mark_.owner_) offset_ = owner_.discard_after(mark_.offset_);
        }
        void commit() noexcept {
            if (mark_.owner_) owner_.unlink(mark_);
        }

    private:
        friend class ArenaMarks;
        Scope(ArenaMarks& owner, Size& offset)
            : owner_(owner), offset_(offset), mark_(owner.save(offset)) {}
        ArenaMarks& owner_;
        Size& offset_;
        Mark mark_;
    };

    ~ArenaMarks() { clear(); }
    ArenaMarks() = default;
    ArenaMarks(const ArenaMarks&) = delete;
    ArenaMarks& operator=(const ArenaMarks&) = delete;

    Mark save(Size offset) const { return Mark(*this, offset); }
    Scope scoped_rewind(Size& offset) { return Scope(*this, offset); }

    Size rewind(const Mark& mark, Size used, Size capacity) {
        if (mark.owner_ != this || mark.offset_ > used || mark.offset_ > capacity)
            throw std::invalid_argument("Invalid or stale arena mark");
        return discard_after(mark.offset_);
    }

    void clear() {
        while (latest_) unlink(*latest_);
    }

private:
    Size discard_after(Size offset) noexcept {
        while (latest_ && latest_->offset_ > offset) unlink(*latest_);
        return offset;
    }
    void unlink(Mark& mark) const noexcept {
        if (mark.newer_) mark.newer_->older_ = mark.older_;
        else latest_ = mark.older_;
        if (mark.older_) mark.older_->newer_ = mark.newer_;
        mark.owner_ = nullptr;
    }
    mutable Mark* latest_ = nullptr;
};

}  // namespace fusionrt::detail
