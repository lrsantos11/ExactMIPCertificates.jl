# Native FLINT (`Nemo.QQFieldElem` / `fmpq`) exact rational scalar type with extended `±Inf` support
# for `JuMP.GenericModel{ExactRational}`, `QPSReader.QPSData{ExactRational}`, and sparse linear algebra.

"""
    NemoRational <: Real

Unboxed/inline-64-bit FLINT exact rational scalar (`Nemo.QQFieldElem`, backed by C `fmpq`) augmented
with exact extended-real infinity tag `inf::Int8` (`0` = finite rational, `+1` = `+∞`, `-1` = `-∞`).
Avoids heap-allocated `BigInt` temporaries whenever numerator and denominator fit within 62 bits
while scaling seamlessly to arbitrary-precision GMP rationals.
"""
struct NemoRational <: Real
  val::Nemo.QQFieldElem
  inf::Int8
end

const ExactRational = NemoRational
const POS_INF = NemoRational(Nemo.QQFieldElem(0), Int8(1))
const NEG_INF = NemoRational(Nemo.QQFieldElem(0), Int8(-1))

@inline NemoRational(x::NemoRational) = x
@inline NemoRational(q::Nemo.QQFieldElem) = NemoRational(q, Int8(0))
@inline NemoRational(z::Nemo.ZZRingElem) = NemoRational(Nemo.QQ(z), Int8(0))
@inline NemoRational(n::Int) = NemoRational(Nemo.QQ(n), Int8(0))

@inline function NemoRational(n::Integer)
  if typemin(Int) <= n <= typemax(Int)
    return NemoRational(Nemo.QQ(Int(n)), Int8(0))
  end
  return NemoRational(Nemo.QQ(Nemo.ZZ(n)), Int8(0))
end

@inline function NemoRational(n::Nemo.ZZRingElem, d::Nemo.ZZRingElem)
  if Nemo.iszero(d)
    Nemo.iszero(n) && throw(DivideError())
    return n > 0 ? POS_INF : NEG_INF
  end
  return NemoRational(Nemo.QQ(n, d), Int8(0))
end

@inline function NemoRational(n::Integer, d::Integer)
  if iszero(d)
    iszero(n) && throw(DivideError())
    return n > 0 ? POS_INF : NEG_INF
  end
  if (typemin(Int) < n <= typemax(Int)) && (typemin(Int) < d <= typemax(Int))
    return NemoRational(Nemo.QQ(Int(n), Int(d)), Int8(0))
  end
  return NemoRational(Nemo.QQ(Nemo.ZZ(n), Nemo.ZZ(d)), Int8(0))
end

@inline NemoRational(r::Rational{T}) where {T <: Integer} =
  NemoRational(numerator(r), denominator(r))

function NemoRational(x::AbstractFloat)
  isnan(x) && throw(InexactError(:NemoRational, NemoRational, x))
  !isfinite(x) && return (x > 0 ? POS_INF : NEG_INF)
  return NemoRational(Rational{BigInt}(x))
end

Base.convert(::Type{NemoRational}, x::NemoRational) = x
Base.convert(::Type{NemoRational}, x::Nemo.QQFieldElem) = NemoRational(x, Int8(0))
Base.convert(::Type{NemoRational}, x::Nemo.ZZRingElem) = NemoRational(Nemo.QQ(x), Int8(0))
Base.convert(::Type{NemoRational}, x::Real) = NemoRational(x)

Base.promote_rule(::Type{NemoRational}, ::Type{T}) where {T <: Integer} = NemoRational
Base.promote_rule(::Type{NemoRational}, ::Type{Rational{T}}) where {T <: Integer} = NemoRational
Base.promote_rule(::Type{NemoRational}, ::Type{Float64}) = Float64
Base.promote_rule(::Type{NemoRational}, ::Type{Float32}) = Float64
Base.promote_rule(::Type{NemoRational}, ::Type{BigFloat}) = BigFloat

@inline Base.zero(::Type{NemoRational}) = NemoRational(zero(Nemo.QQ), Int8(0))
@inline Base.zero(::NemoRational) = NemoRational(zero(Nemo.QQ), Int8(0))
@inline Base.one(::Type{NemoRational}) = NemoRational(one(Nemo.QQ), Int8(0))
@inline Base.one(::NemoRational) = NemoRational(one(Nemo.QQ), Int8(0))
@inline Base.typemax(::Type{NemoRational}) = POS_INF
@inline Base.typemin(::Type{NemoRational}) = NEG_INF

@inline Base.isfinite(x::NemoRational) = x.inf == Int8(0)
@inline Base.isinf(x::NemoRational) = x.inf != Int8(0)
@inline Base.isnan(::NemoRational) = false
@inline Base.iszero(x::NemoRational) = x.inf == Int8(0) && Nemo.iszero(x.val)
@inline Base.isone(x::NemoRational) = x.inf == Int8(0) && Nemo.isone(x.val)
@inline Base.isinteger(x::NemoRational) = x.inf == Int8(0) && Nemo.isone(Nemo.denominator(x.val))
@inline Base.signbit(x::NemoRational) = x.inf == Int8(0) ? (x.val < 0) : (x.inf < Int8(0))
@inline Base.abs(x::NemoRational) = x.inf == Int8(0) ? NemoRational(abs(x.val), Int8(0)) : POS_INF
@inline Base.abs2(x::NemoRational) = x * x
@inline Base.conj(x::NemoRational) = x
@inline Base.real(x::NemoRational) = x

@inline Base.numerator(x::NemoRational) =
  x.inf == Int8(0) ? Nemo.numerator(x.val) : Nemo.ZZ(Int(x.inf))
@inline Base.denominator(x::NemoRational) = x.inf == Int8(0) ? Nemo.denominator(x.val) : Nemo.ZZ(0)

@inline function Base.Float64(x::NemoRational)
  x.inf == Int8(0) && return Float64(x.val)
  return x.inf > Int8(0) ? Inf : -Inf
end
Base.Float32(x::NemoRational) = Float32(Float64(x))
Base.AbstractFloat(x::NemoRational) = Float64(x)
Base.float(::Type{NemoRational}) = Float64

function Base.BigFloat(x::NemoRational)
  x.inf != Int8(0) && return (x.inf > Int8(0) ? BigFloat(Inf) : BigFloat(-Inf))
  return BigFloat(BigInt(Nemo.numerator(x.val))) / BigFloat(BigInt(Nemo.denominator(x.val)))
end

function (::Type{Rational{BigInt}})(x::NemoRational)
  x.inf != Int8(0) && return (x.inf > Int8(0) ? (BigInt(1) // BigInt(0)) : (BigInt(-1) // BigInt(0)))
  return BigInt(Nemo.numerator(x.val)) // BigInt(Nemo.denominator(x.val))
end

@inline Base.floor(x::NemoRational) = x.inf == Int8(0) ? NemoRational(floor(x.val), Int8(0)) : x
@inline Base.ceil(x::NemoRational) = x.inf == Int8(0) ? NemoRational(ceil(x.val), Int8(0)) : x
@inline function Base.round(x::NemoRational)
  x.inf != Int8(0) && return x
  half = Nemo.QQ(1, 2)
  return x.val >= 0 ? NemoRational(floor(x.val + half), Int8(0)) :
         NemoRational(ceil(x.val - half), Int8(0))
end

Base.floor(::Type{BigInt}, x::NemoRational) = BigInt(Nemo.numerator(floor(x).val))
Base.ceil(::Type{BigInt}, x::NemoRational) = BigInt(Nemo.numerator(ceil(x).val))
Base.round(::Type{BigInt}, x::NemoRational) = BigInt(Nemo.numerator(round(x).val))
Base.floor(::Type{T}, x::NemoRational) where {T <: Integer} = T(floor(BigInt, x))
Base.ceil(::Type{T}, x::NemoRational) where {T <: Integer} = T(ceil(BigInt, x))
Base.round(::Type{T}, x::NemoRational) where {T <: Integer} = T(round(BigInt, x))
Base.trunc(::Type{T}, x::NemoRational) where {T <: Integer} =
  x >= zero(NemoRational) ? floor(T, x) : ceil(T, x)

@inline Base.:+(x::NemoRational) = x
@inline Base.:-(x::NemoRational) =
  x.inf == Int8(0) ? NemoRational(-x.val, Int8(0)) : NemoRational(x.val, -x.inf)

@inline function Base.:+(a::NemoRational, b::NemoRational)
  (a.inf | b.inf) == Int8(0) && return NemoRational(a.val + b.val, Int8(0))
  a.inf == Int8(0) && return b
  b.inf == Int8(0) && return a
  a.inf == b.inf && return a
  throw(DomainError((a, b), "Indeterminate Inf - Inf in NemoRational"))
end

@inline function Base.:-(a::NemoRational, b::NemoRational)
  (a.inf | b.inf) == Int8(0) && return NemoRational(a.val - b.val, Int8(0))
  return a + (-b)
end

@inline function Base.:*(a::NemoRational, b::NemoRational)
  (a.inf | b.inf) == Int8(0) && return NemoRational(a.val * b.val, Int8(0))
  (iszero(a) || iszero(b)) &&
    throw(DomainError((a, b), "Indeterminate 0 * Inf in NemoRational"))
  sa = a.inf == Int8(0) ? (a.val > 0 ? Int8(1) : Int8(-1)) : a.inf
  sb = b.inf == Int8(0) ? (b.val > 0 ? Int8(1) : Int8(-1)) : b.inf
  return sa == sb ? POS_INF : NEG_INF
end

@inline function Base.:/(a::NemoRational, b::NemoRational)
  if (a.inf | b.inf) == Int8(0)
    if Nemo.iszero(b.val)
      Nemo.iszero(a.val) && throw(DivideError())
      return a.val > 0 ? POS_INF : NEG_INF
    end
    return NemoRational(a.val // b.val, Int8(0))
  end
  if b.inf != Int8(0)
    a.inf != Int8(0) && throw(DomainError((a, b), "Indeterminate Inf / Inf in NemoRational"))
    return zero(NemoRational)
  end
  Nemo.iszero(b.val) && return a
  return b.val > 0 ? a : -a
end

@inline Base.:(//)(a::NemoRational, b::NemoRational) = a / b
@inline Base.:(//)(a::NemoRational, b::Integer) = a / NemoRational(b)
@inline Base.:(//)(a::Integer, b::NemoRational) = NemoRational(a) / b
@inline Base.inv(a::NemoRational) = one(NemoRational) / a

function Base.:^(a::NemoRational, p::Integer)
  a.inf == Int8(0) && return NemoRational(a.val^Int(p), Int8(0))
  p == 0 && return one(NemoRational)
  p < 0 && return zero(NemoRational)
  return (a.inf < Int8(0) && isodd(p)) ? NEG_INF : POS_INF
end

@inline function Base.:(==)(a::NemoRational, b::NemoRational)
  a.inf == b.inf || return false
  return a.inf != Int8(0) || a.val == b.val
end
@inline Base.:(==)(a::NemoRational, b::Rational{T}) where {T <: Integer} = (a == NemoRational(b))
@inline Base.:(==)(a::Rational{T}, b::NemoRational) where {T <: Integer} = (NemoRational(a) == b)
@inline Base.:(==)(a::NemoRational, b::Integer) =
  (a.inf == Int8(0) && Nemo.isone(Nemo.denominator(a.val)) && Nemo.numerator(a.val) == b)
@inline Base.:(==)(a::Integer, b::NemoRational) = (b == a)

@inline function Base.:<(a::NemoRational, b::NemoRational)
  (a.inf | b.inf) == Int8(0) && return a.val < b.val
  a.inf == b.inf && return false
  return a.inf < b.inf
end

@inline function Base.:<=(a::NemoRational, b::NemoRational)
  (a.inf | b.inf) == Int8(0) && return a.val <= b.val
  a.inf == b.inf && return true
  return a.inf < b.inf
end

function Base.hash(x::NemoRational, h::UInt)
  x.inf != Int8(0) && return hash(x.inf > Int8(0) ? Inf : -Inf, h)
  return hash(x.val, h)
end

function Base.show(io::IO, x::NemoRational)
  if x.inf > Int8(0)
    print(io, "1//0")
  elseif x.inf < Int8(0)
    print(io, "-1//0")
  else
    print(io, Nemo.numerator(x.val), "//", Nemo.denominator(x.val))
  end
end

function _parse_zz_str(s::AbstractString)
  vi = tryparse(Int64, s)
  vi !== nothing && return Nemo.ZZ(vi)
  s_clean = startswith(s, '+') ? SubString(s, nextind(s, firstindex(s))) : s
  return parse(Nemo.ZZRingElem, s_clean)
end

function Base.parse(::Type{NemoRational}, raw::AbstractString)
  s = strip(raw)
  isempty(s) && throw(ArgumentError("Cannot parse empty string as NemoRational"))

  low = lowercase(s)
  (low == "inf" || low == "+inf" || low == "infinity" || low == "+infinity") && return POS_INF
  (low == "-inf" || low == "-infinity") && return NEG_INF

  # Fraction "p//q" or "p/q"
  if occursin('/', s)
    sep = occursin("//", s) ? "//" : "/"
    parts = split(s, sep)
    length(parts) == 2 || throw(ArgumentError("Invalid rational literal: $raw"))
    p_str, q_str = strip(parts[1]), strip(parts[2])
    pi = tryparse(Int64, p_str)
    qi = tryparse(Int64, q_str)
    if pi !== nothing && qi !== nothing && typemin(Int64) < pi && typemin(Int64) < qi
      return NemoRational(Int(pi), Int(qi))
    end
    return NemoRational(_parse_zz_str(p_str), _parse_zz_str(q_str))
  end

  # Fast integer path when no decimal point or exponent marker is present
  if !occursin('.', s) &&
     !occursin('e', s) &&
     !occursin('E', s) &&
     !occursin('d', s) &&
     !occursin('D', s)
    vi = tryparse(Int64, s)
    vi !== nothing && return NemoRational(Nemo.QQ(vi), Int8(0))
    return NemoRational(Nemo.QQ(_parse_zz_str(s)), Int8(0))
  end

  # Exact decimal / scientific parser (`± d1..dp . dp+1..dq [e|E|d|D ±exp]`) directly via FLINT ZZ
  sgn = 1
  idx = firstindex(s)
  if s[idx] == '+'
    idx = nextind(s, idx)
  elseif s[idx] == '-'
    sgn = -1
    idx = nextind(s, idx)
  end

  body = SubString(s, idx)
  exp_pos = findfirst(c -> c == 'e' || c == 'E' || c == 'd' || c == 'D', body)
  mant_str, exp_val = if exp_pos === nothing
    (body, 0)
  else
    (
      SubString(body, 1, prevind(body, exp_pos)),
      parse(Int, SubString(body, nextind(body, exp_pos))),
    )
  end

  dot_pos = findfirst(==('.'), mant_str)
  digits_str, frac_len = if dot_pos === nothing
    (String(mant_str), 0)
  else
    int_part = SubString(mant_str, 1, prevind(mant_str, dot_pos))
    frac_part = SubString(mant_str, nextind(mant_str, dot_pos))
    (string(int_part, frac_part), ncodeunits(frac_part))
  end

  isempty(digits_str) && throw(ArgumentError("Invalid decimal literal: $raw"))
  all(isdigit, digits_str) || throw(ArgumentError("Invalid decimal digits in literal: $raw"))

  num_zz = _parse_zz_str(digits_str)
  sgn < 0 && (num_zz = -num_zz)
  Nemo.iszero(num_zz) && return zero(NemoRational)

  shift = exp_val - frac_len
  if shift >= 0
    return NemoRational(Nemo.QQ(num_zz * (Nemo.ZZ(10)^shift)), Int8(0))
  else
    return NemoRational(Nemo.QQ(num_zz, Nemo.ZZ(10)^(-shift)), Int8(0))
  end
end
