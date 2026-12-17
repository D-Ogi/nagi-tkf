//! Exact arbitrary-precision signed integer (`BigInt`) and reduced rational (`BigRat`).
//! Enforces `MAX_RATIONAL_BITS = 4096` fail-closed on every `BigRat` construction and operation.

use std::cmp::Ordering;
use std::fmt;

pub const MAX_RATIONAL_BITS: usize = 4096;
pub const MAX_RATIONAL_STR_LEN: usize = 256;

#[derive(Clone, Eq, PartialEq, Hash)]
pub struct BigInt {
    /// -1 for negative, 0 for zero, 1 for positive.
    sign: i8,
    /// Little-endian base 2^32 limbs, normalized with no trailing zero limbs.
    limbs: Vec<u32>,
}

impl BigInt {
    pub fn zero() -> Self {
        Self {
            sign: 0,
            limbs: Vec::new(),
        }
    }

    pub fn one() -> Self {
        Self {
            sign: 1,
            limbs: vec![1],
        }
    }

    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let sign = if v < 0 { -1 } else { 1 };
        let mag = v.unsigned_abs();
        Self::from_sign_u64(sign, mag)
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        Self::from_sign_u64(1, v)
    }

    pub fn from_usize(v: usize) -> Self {
        Self::from_u64(v as u64)
    }

    fn from_sign_u64(sign: i8, mag: u64) -> Self {
        if mag == 0 || sign == 0 {
            return Self::zero();
        }
        let lo = mag as u32;
        let hi = (mag >> 32) as u32;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { sign, limbs }
    }

    fn from_parts(sign: i8, mut limbs: Vec<u32>) -> Self {
        trim_mag(&mut limbs);
        if limbs.is_empty() || sign == 0 {
            Self::zero()
        } else {
            Self { sign, limbs }
        }
    }

    pub fn is_zero(&self) -> bool {
        self.sign == 0
    }

    pub fn is_positive(&self) -> bool {
        self.sign > 0
    }

    pub fn is_negative(&self) -> bool {
        self.sign < 0
    }

    pub fn is_one(&self) -> bool {
        self.sign == 1 && self.limbs.len() == 1 && self.limbs[0] == 1
    }

    pub fn bit_len(&self) -> usize {
        if let Some(&top) = self.limbs.last() {
            (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
        } else {
            0
        }
    }

    pub fn neg(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: -self.sign,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn abs(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: 1,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn to_i64(&self) -> Option<i64> {
        match self.sign {
            0 => Some(0),
            1 => {
                let mag = self.mag_to_u64()?;
                i64::try_from(mag).ok()
            }
            -1 => {
                let mag = self.mag_to_u64()?;
                if mag == (i64::MAX as u64) + 1 {
                    Some(i64::MIN)
                } else if mag <= i64::MAX as u64 {
                    Some(-(mag as i64))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn to_u64(&self) -> Option<u64> {
        if self.sign < 0 {
            return None;
        }
        self.mag_to_u64()
    }

    pub fn to_usize(&self) -> Option<usize> {
        let u = self.to_u64()?;
        usize::try_from(u).ok()
    }

    fn mag_to_u64(&self) -> Option<u64> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0] as u64),
            2 => Some((self.limbs[0] as u64) | ((self.limbs[1] as u64) << 32)),
            _ => None,
        }
    }

    pub fn parse_signed_decimal(s: &str) -> Result<Self, String> {
        if s.is_empty() {
            return Err("empty integer string".to_string());
        }
        let bytes = s.as_bytes();
        let (sign, digits) = match bytes[0] {
            b'+' => (1i8, &bytes[1..]),
            b'-' => (-1i8, &bytes[1..]),
            _ => (1i8, bytes),
        };
        if digits.is_empty() {
            return Err("integer has no digits".to_string());
        }
        if !digits.iter().all(|b| b.is_ascii_digit()) {
            return Err("invalid digit in integer".to_string());
        }
        let mut mag: Vec<u32> = Vec::new();
        let mut idx = 0usize;
        while idx < digits.len() {
            let end = (idx + 9).min(digits.len());
            let mut chunk: u32 = 0;
            let mut mult: u32 = 1;
            for &b in &digits[idx..end] {
                chunk = chunk * 10 + (b - b'0') as u32;
                mult *= 10;
            }
            mul_add_mag_u32(&mut mag, mult, chunk);
            idx = end;
        }
        Ok(Self::from_parts(sign, mag))
    }

    pub fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut cur = self.limbs.clone();
        let mut chunks: Vec<u32> = Vec::new();
        while !cur.is_empty() {
            let (q, r) = div_rem_mag_u32(&cur, 1_000_000_000);
            chunks.push(r);
            cur = q;
        }
        let mut out = String::with_capacity(chunks.len() * 9 + 1);
        if self.sign < 0 {
            out.push('-');
        }
        if let Some(&top) = chunks.last() {
            out.push_str(&top.to_string());
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                out.push_str(&format!("{:09}", c));
            }
        }
        out
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if self.sign == rhs.sign {
            Self::from_parts(self.sign, add_mag(&self.limbs, &rhs.limbs))
        } else {
            match cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::from_parts(self.sign, sub_mag(&self.limbs, &rhs.limbs)),
                Ordering::Less => Self::from_parts(rhs.sign, sub_mag(&rhs.limbs, &self.limbs)),
            }
        }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        Self::from_parts(self.sign * rhs.sign, mul_mag(&self.limbs, &rhs.limbs))
    }

    pub fn div_rem(&self, rhs: &Self) -> Result<(Self, Self), String> {
        if rhs.is_zero() {
            return Err("division by zero".to_string());
        }
        if self.is_zero() {
            return Ok((Self::zero(), Self::zero()));
        }
        let (q_mag, r_mag) = div_rem_mag(&self.limbs, &rhs.limbs);
        let q = Self::from_parts(self.sign * rhs.sign, q_mag);
        let r = Self::from_parts(self.sign, r_mag);
        Ok((q, r))
    }

    pub fn div_exact(&self, rhs: &Self) -> Result<Self, String> {
        let (q, r) = self.div_rem(rhs)?;
        if !r.is_zero() {
            return Err("non-exact division".to_string());
        }
        Ok(q)
    }

    pub fn gcd(&self, rhs: &Self) -> Self {
        Self::from_parts(1, gcd_mag(&self.limbs, &rhs.limbs))
    }

    #[cfg(test)]
    pub fn pow_u32(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.sign.cmp(&other.sign) {
            Ordering::Equal => match self.sign {
                0 => Ordering::Equal,
                1 => cmp_mag(&self.limbs, &other.limbs),
                -1 => cmp_mag(&other.limbs, &self.limbs),
                _ => Ordering::Equal,
            },
            ord => ord,
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal_string())
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal_string())
    }
}

fn trim_mag(a: &mut Vec<u32>) {
    while a.last() == Some(&0) {
        a.pop();
    }
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for i in (0..a.len()).rev() {
                match a[i].cmp(&b[i]) {
                    Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry: u64 = 0;
    for i in 0..n {
        let av = *a.get(i).unwrap_or(&0) as u64;
        let bv = *b.get(i).unwrap_or(&0) as u64;
        let sum = av + bv + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow: u64 = 0;
    for i in 0..a.len() {
        let av = a[i] as u64;
        let bv = *b.get(i).unwrap_or(&0) as u64 + borrow;
        if av >= bv {
            out.push((av - bv) as u32);
            borrow = 0;
        } else {
            out.push(((1u64 << 32) + av - bv) as u32);
            borrow = 1;
        }
    }
    trim_mag(&mut out);
    out
}

fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &av) in a.iter().enumerate() {
        let av64 = av as u64;
        let mut carry: u64 = 0;
        for (j, &bv) in b.iter().enumerate() {
            let acc = (out[i + j] as u64) + av64 * (bv as u64) + carry;
            out[i + j] = acc as u32;
            carry = acc >> 32;
        }
        out[i + b.len()] = carry as u32;
    }
    trim_mag(&mut out);
    out
}

fn mul_add_mag_u32(a: &mut Vec<u32>, mult: u32, add: u32) {
    let mult64 = mult as u64;
    let mut carry: u64 = add as u64;
    for limb in a.iter_mut() {
        let acc = (*limb as u64) * mult64 + carry;
        *limb = acc as u32;
        carry = acc >> 32;
    }
    if carry != 0 {
        a.push(carry as u32);
    }
    trim_mag(a);
}

fn div_rem_mag_u32(a: &[u32], d: u32) -> (Vec<u32>, u32) {
    let d64 = d as u64;
    let mut q = vec![0u32; a.len()];
    let mut rem: u64 = 0;
    for i in (0..a.len()).rev() {
        let cur = (rem << 32) | (a[i] as u64);
        q[i] = (cur / d64) as u32;
        rem = cur % d64;
    }
    trim_mag(&mut q);
    (q, rem as u32)
}

fn shl_mag(a: &[u32], bits: u32) -> Vec<u32> {
    if a.is_empty() || bits == 0 {
        return a.to_vec();
    }
    let word_shift = (bits / 32) as usize;
    let bit_shift = bits % 32;
    let mut out = vec![0u32; word_shift + a.len() + 1];
    if bit_shift == 0 {
        out[word_shift..word_shift + a.len()].copy_from_slice(a);
    } else {
        let mut carry: u32 = 0;
        for (i, &v) in a.iter().enumerate() {
            out[word_shift + i] = (v << bit_shift) | carry;
            carry = v >> (32 - bit_shift);
        }
        out[word_shift + a.len()] = carry;
    }
    trim_mag(&mut out);
    out
}

fn shr_mag(a: &[u32], bits: u32) -> Vec<u32> {
    if a.is_empty() || bits == 0 {
        return a.to_vec();
    }
    let word_shift = (bits / 32) as usize;
    if word_shift >= a.len() {
        return Vec::new();
    }
    let bit_shift = bits % 32;
    let new_len = a.len() - word_shift;
    let mut out = vec![0u32; new_len];
    if bit_shift == 0 {
        out.copy_from_slice(&a[word_shift..]);
    } else {
        let mut carry: u32 = 0;
        for i in (0..new_len).rev() {
            let v = a[word_shift + i];
            out[i] = (v >> bit_shift) | carry;
            carry = v << (32 - bit_shift);
        }
    }
    trim_mag(&mut out);
    out
}

fn trailing_zeros_mag(a: &[u32]) -> u32 {
    for (i, &v) in a.iter().enumerate() {
        if v != 0 {
            return (i as u32) * 32 + v.trailing_zeros();
        }
    }
    0
}

/// Knuth Algorithm D for unsigned base-2^32 division.
fn div_rem_mag(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if v.len() == 1 {
        let (q, r) = div_rem_mag_u32(u, v[0]);
        let r_vec = if r == 0 { Vec::new() } else { vec![r] };
        return (q, r_vec);
    }
    match cmp_mag(u, v) {
        Ordering::Less => return (Vec::new(), u.to_vec()),
        Ordering::Equal => return (vec![1], Vec::new()),
        Ordering::Greater => {}
    }

    let n = v.len();
    let m = u.len() - n;
    let shift = v[n - 1].leading_zeros();
    let vn = shl_mag(v, shift);
    let mut un = shl_mag(u, shift);
    un.resize(m + n + 1, 0);

    let vn1 = vn[n - 1] as u64;
    let vn2 = vn[n - 2] as u64;
    let mut q = vec![0u32; m + 1];

    for j in (0..=m).rev() {
        let top = ((un[j + n] as u64) << 32) | (un[j + n - 1] as u64);
        let mut qhat = top / vn1;
        let mut rhat = top % vn1;
        let un_j_n_2 = un[j + n - 2] as u64;
        while qhat >= (1u64 << 32) || (qhat * vn2) > ((rhat << 32) | un_j_n_2) {
            qhat -= 1;
            rhat += vn1;
            if rhat >= (1u64 << 32) {
                break;
            }
        }

        // Multiply and subtract qhat * vn from un[j..=j+n].
        let mut carry: i128 = 0;
        for i in 0..n {
            let p = (qhat as i128) * (vn[i] as i128);
            let t = (un[j + i] as i128) - (p & 0xFFFF_FFFF) - carry;
            un[j + i] = (t & 0xFFFF_FFFF) as u32;
            carry = (p >> 32) - (t >> 32);
        }
        let t = (un[j + n] as i128) - carry;
        un[j + n] = (t & 0xFFFF_FFFF) as u32;

        if t < 0 {
            qhat -= 1;
            let mut add_carry: u64 = 0;
            for i in 0..n {
                let s = (un[j + i] as u64) + (vn[i] as u64) + add_carry;
                un[j + i] = s as u32;
                add_carry = s >> 32;
            }
            un[j + n] = un[j + n].wrapping_add(add_carry as u32);
        }
        q[j] = qhat as u32;
    }

    trim_mag(&mut q);
    let mut rem = un[..n].to_vec();
    trim_mag(&mut rem);
    let rem = shr_mag(&rem, shift);
    (q, rem)
}

/// Stein's binary GCD on unsigned magnitudes.
fn gcd_mag(a_in: &[u32], b_in: &[u32]) -> Vec<u32> {
    if a_in.is_empty() {
        return b_in.to_vec();
    }
    if b_in.is_empty() {
        return a_in.to_vec();
    }
    let tz_a = trailing_zeros_mag(a_in);
    let tz_b = trailing_zeros_mag(b_in);
    let common = tz_a.min(tz_b);
    let mut a = shr_mag(a_in, tz_a);
    let mut b = shr_mag(b_in, tz_b);

    loop {
        match cmp_mag(&a, &b) {
            Ordering::Equal => break,
            Ordering::Greater => {
                a = sub_mag(&a, &b);
                let tz = trailing_zeros_mag(&a);
                a = shr_mag(&a, tz);
            }
            Ordering::Less => {
                b = sub_mag(&b, &a);
                let tz = trailing_zeros_mag(&b);
                b = shr_mag(&b, tz);
            }
        }
    }
    shl_mag(&a, common)
}

#[derive(Clone, Eq, PartialEq, Hash)]
pub struct BigRat {
    num: BigInt,
    den: BigInt,
}

impl BigRat {
    pub fn zero() -> Self {
        Self {
            num: BigInt::zero(),
            den: BigInt::one(),
        }
    }

    pub fn one() -> Self {
        Self {
            num: BigInt::one(),
            den: BigInt::one(),
        }
    }

    pub fn from_i64(v: i64) -> Self {
        Self {
            num: BigInt::from_i64(v),
            den: BigInt::one(),
        }
    }

    pub fn from_bigint(v: BigInt) -> Result<Self, String> {
        if v.bit_len() > MAX_RATIONAL_BITS {
            return Err(format!(
                "rational numerator exceeds {} bits",
                MAX_RATIONAL_BITS
            ));
        }
        Ok(Self {
            num: v,
            den: BigInt::one(),
        })
    }

    pub fn from_num_den(num: BigInt, den: BigInt) -> Result<Self, String> {
        if den.is_zero() {
            return Err("rational denominator is zero".to_string());
        }
        if num.is_zero() {
            return Ok(Self::zero());
        }
        let (n, d) = if den.is_negative() {
            (num.neg(), den.neg())
        } else {
            (num, den)
        };
        let g = n.gcd(&d);
        let rn = if g.is_one() { n } else { n.div_exact(&g)? };
        let rd = if g.is_one() { d } else { d.div_exact(&g)? };
        if rn.bit_len() > MAX_RATIONAL_BITS || rd.bit_len() > MAX_RATIONAL_BITS {
            return Err(format!(
                "rational bit length exceeds MAX_RATIONAL_BITS ({})",
                MAX_RATIONAL_BITS
            ));
        }
        Ok(Self { num: rn, den: rd })
    }

    pub fn parse_str(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() || s.len() > MAX_RATIONAL_STR_LEN {
            return Err("rational string length out of bounds".to_string());
        }
        if s.contains('.') || s.contains('e') || s.contains('E') {
            return Err("floating-point notation forbidden in exact rational".to_string());
        }
        if let Some(slash) = s.find('/') {
            let left = &s[..slash];
            let right = &s[slash + 1..];
            if right.is_empty() || !right.as_bytes().iter().all(|b| b.is_ascii_digit()) {
                return Err(
                    "rational denominator must be unsigned ASCII digits [0-9]+".to_string(),
                );
            }
            let num = BigInt::parse_signed_decimal(left)?;
            let den = BigInt::parse_signed_decimal(right)?;
            Self::from_num_den(num, den)
        } else {
            let num = BigInt::parse_signed_decimal(s)?;
            Self::from_bigint(num)
        }
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    pub fn is_positive(&self) -> bool {
        self.num.is_positive()
    }

    pub fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, String> {
        if self.is_zero() {
            return Ok(rhs.clone());
        }
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        if self.den == rhs.den {
            return Self::from_num_den(self.num.add(&rhs.num), self.den.clone());
        }
        let g = self.den.gcd(&rhs.den);
        let d1 = if g.is_one() {
            self.den.clone()
        } else {
            self.den.div_exact(&g)?
        };
        let d2 = if g.is_one() {
            rhs.den.clone()
        } else {
            rhs.den.div_exact(&g)?
        };
        let num = self.num.mul(&d2).add(&rhs.num.mul(&d1));
        let den = d1.mul(&rhs.den);
        Self::from_num_den(num, den)
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self, String> {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self, String> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        let g1 = self.num.gcd(&rhs.den);
        let g2 = rhs.num.gcd(&self.den);
        let n1 = if g1.is_one() {
            self.num.clone()
        } else {
            self.num.div_exact(&g1)?
        };
        let d2 = if g1.is_one() {
            rhs.den.clone()
        } else {
            rhs.den.div_exact(&g1)?
        };
        let n2 = if g2.is_one() {
            rhs.num.clone()
        } else {
            rhs.num.div_exact(&g2)?
        };
        let d1 = if g2.is_one() {
            self.den.clone()
        } else {
            self.den.div_exact(&g2)?
        };
        Self::from_num_den(n1.mul(&n2), d1.mul(&d2))
    }

    pub fn div(&self, rhs: &Self) -> Result<Self, String> {
        if rhs.is_zero() {
            return Err("division by zero".to_string());
        }
        let inv = if rhs.num.is_negative() {
            Self {
                num: rhs.den.neg(),
                den: rhs.num.neg(),
            }
        } else {
            Self {
                num: rhs.den.clone(),
                den: rhs.num.clone(),
            }
        };
        self.mul(&inv)
    }

    pub fn pow_i32(&self, exp: i32) -> Result<Self, String> {
        if exp == 0 {
            return Ok(Self::one());
        }
        let (base, abs_exp) = if exp < 0 {
            if self.is_zero() {
                return Err("zero raised to negative power".to_string());
            }
            (Self::one().div(self)?, exp.unsigned_abs())
        } else {
            (self.clone(), exp as u32)
        };
        let mut acc = Self::one();
        let mut cur = base;
        let mut e = abs_exp;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&cur)?;
            }
            e >>= 1;
            if e > 0 {
                cur = cur.mul(&cur)?;
            }
        }
        Ok(acc)
    }

    pub fn format_exact(&self) -> String {
        if self.den.is_one() {
            self.num.to_decimal_string()
        } else {
            format!(
                "{}/{}",
                self.num.to_decimal_string(),
                self.den.to_decimal_string()
            )
        }
    }
}

impl Ord for BigRat {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.den == other.den {
            self.num.cmp(&other.num)
        } else {
            self.num.mul(&other.den).cmp(&other.num.mul(&self.den))
        }
    }
}

impl PartialOrd for BigRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_exact())
    }
}

impl fmt::Display for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_exact())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bigint_div_rem_and_gcd() {
        let a = BigInt::parse_signed_decimal("1234567890123456789012345678901234567890").unwrap();
        let b = BigInt::parse_signed_decimal("987654321098765432109876543").unwrap();
        let (q, r) = a.div_rem(&b).unwrap();
        assert_eq!(q.mul(&b).add(&r), a);
        assert!(r >= BigInt::zero() && r < b);

        // Edge case for Knuth D add-back / multi-limb divisor with top bit 0
        let x = BigInt::from_u64(u64::MAX).mul(&BigInt::from_u64(u64::MAX));
        let y = BigInt::from_u64((1u64 << 33) + 7);
        let (qx, rx) = x.div_rem(&y).unwrap();
        assert_eq!(qx.mul(&y).add(&rx), x);
        assert!(rx >= BigInt::zero() && rx < y);

        let g1 = BigInt::from_i64(48 * 1000003).mul(&BigInt::from_i64(97));
        let g2 = BigInt::from_i64(18 * 1000003).mul(&BigInt::from_i64(97));
        assert_eq!(g1.gcd(&g2), BigInt::from_i64(6 * 1000003 * 97));
    }

    #[test]
    fn bigrat_bit_cap_enforced() {
        let two = BigInt::from_i64(2);
        let ok = two.pow_u32(4095);
        assert_eq!(ok.bit_len(), 4096);
        assert!(BigRat::from_bigint(ok.clone()).is_ok());

        let too_big = two.pow_u32(4096);
        assert_eq!(too_big.bit_len(), 4097);
        assert!(BigRat::from_bigint(too_big).is_err());

        // Arithmetic overflow cap check
        let r = BigRat::from_bigint(ok).unwrap();
        assert!(r.mul(&r).is_err());
    }

    #[test]
    fn bigrat_parse_and_format() {
        assert_eq!(BigRat::parse_str(" -6/9 ").unwrap().format_exact(), "-2/3");
        assert_eq!(BigRat::parse_str("-1/2").unwrap().format_exact(), "-1/2");
        assert_eq!(BigRat::parse_str("+1/2").unwrap().format_exact(), "1/2");
        assert_eq!(BigRat::parse_str("0/7").unwrap().format_exact(), "0");
        assert!(BigRat::parse_str("1/-2").is_err());
        assert!(BigRat::parse_str("1/+2").is_err());
        assert!(BigRat::parse_str("10/-5").is_err());
        assert!(BigRat::parse_str("1_000").is_err());
        assert!(BigRat::parse_str("1 / 2").is_err());
        assert!(BigRat::parse_str("1.5").is_err());
        assert!(BigRat::parse_str("1e3").is_err());
        assert!(BigRat::parse_str("1/0").is_err());
    }
}
