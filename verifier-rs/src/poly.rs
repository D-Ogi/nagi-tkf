//! Exact multivariate sparse polynomials (`Poly`) and normalized rational functions (`RatFunc`)
//! over Q(vars), enforcing MAX_POLY_VARS, MAX_POLY_DEGREE, MAX_POLY_TERMS, MAX_RATIONAL_BITS.

use std::collections::{BTreeMap, BTreeSet};

use crate::bigint::BigRat;

pub const MAX_POLY_VARS: usize = 16;
pub const MAX_POLY_DEGREE: u32 = 32;
pub const MAX_POLY_TERMS: usize = 1024;

/// Canonical monomial: sorted `(var_name, exponent)` pairs with `exponent >= 1`.
pub type Monomial = Vec<(String, u32)>;

pub fn monomial_degree(m: &Monomial) -> u32 {
    m.iter().map(|(_, e)| *e).sum()
}

pub fn monomial_var_exp(m: &Monomial, var: &str) -> u32 {
    for (v, e) in m {
        if v == var {
            return *e;
        }
    }
    0
}

pub fn monomial_mul(a: &Monomial, b: &Monomial) -> Result<Monomial, String> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut deg: u32 = 0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => {
                deg = deg.saturating_add(a[i].1);
                out.push(a[i].clone());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                deg = deg.saturating_add(b[j].1);
                out.push(b[j].clone());
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let e = a[i].1.saturating_add(b[j].1);
                deg = deg.saturating_add(e);
                out.push((a[i].0.clone(), e));
                i += 1;
                j += 1;
            }
        }
        if deg > MAX_POLY_DEGREE {
            return Err(format!("polynomial degree exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
        }
    }
    while i < a.len() {
        deg = deg.saturating_add(a[i].1);
        if deg > MAX_POLY_DEGREE {
            return Err(format!("polynomial degree exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
        }
        out.push(a[i].clone());
        i += 1;
    }
    while j < b.len() {
        deg = deg.saturating_add(b[j].1);
        if deg > MAX_POLY_DEGREE {
            return Err(format!("polynomial degree exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
        }
        out.push(b[j].clone());
        j += 1;
    }
    Ok(out)
}

fn monomial_without_var(m: &Monomial, var: &str) -> (Monomial, u32) {
    let mut out = Vec::with_capacity(m.len());
    let mut exp = 0u32;
    for (v, e) in m {
        if v == var {
            exp = *e;
        } else {
            out.push((v.clone(), *e));
        }
    }
    (out, exp)
}

fn monomial_div_var_pow(m: &Monomial, var: &str, k: u32) -> Monomial {
    if k == 0 {
        return m.clone();
    }
    let mut out = Vec::with_capacity(m.len());
    for (v, e) in m {
        if v == var {
            if *e > k {
                out.push((v.clone(), *e - k));
            }
        } else {
            out.push((v.clone(), *e));
        }
    }
    out
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Poly {
    pub terms: BTreeMap<Monomial, BigRat>,
}

impl Poly {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn one() -> Self {
        Self::from_rat(BigRat::one())
    }

    pub fn from_rat(c: BigRat) -> Self {
        if c.is_zero() {
            Self::zero()
        } else {
            let mut terms = BTreeMap::new();
            terms.insert(Vec::new(), c);
            Self { terms }
        }
    }

    pub fn var(name: &str) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(vec![(name.to_string(), 1)], BigRat::one());
        Self { terms }
    }

    pub fn from_terms(terms: BTreeMap<Monomial, BigRat>) -> Result<Self, String> {
        let mut clean = BTreeMap::new();
        let mut vars: BTreeSet<String> = BTreeSet::new();
        for (m, c) in terms {
            if c.is_zero() {
                continue;
            }
            if monomial_degree(&m) > MAX_POLY_DEGREE {
                return Err(format!("polynomial degree exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
            }
            for (v, _) in &m {
                vars.insert(v.clone());
            }
            if vars.len() > MAX_POLY_VARS {
                return Err(format!("polynomial distinct variables exceed MAX_POLY_VARS ({})", MAX_POLY_VARS));
            }
            clean.insert(m, c);
            if clean.len() > MAX_POLY_TERMS {
                return Err(format!("polynomial terms exceed MAX_POLY_TERMS ({})", MAX_POLY_TERMS));
            }
        }
        Ok(Self { terms: clean })
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn is_one(&self) -> bool {
        self.terms.len() == 1
            && self
                .terms
                .get(&Vec::new())
                .map(|c| c.is_one())
                .unwrap_or(false)
    }

    pub fn is_const(&self) -> bool {
        self.terms.keys().all(|m| m.is_empty())
    }

    pub fn contains_var(&self, var: &str) -> bool {
        self.terms.keys().any(|m| monomial_var_exp(m, var) > 0)
    }

    pub fn vars(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for m in self.terms.keys() {
            for (v, _) in m {
                out.insert(v.clone());
            }
        }
        out
    }

    pub fn degree_in(&self, var: &str) -> u32 {
        let mut max_d = 0u32;
        for m in self.terms.keys() {
            max_d = max_d.max(monomial_var_exp(m, var));
        }
        max_d
    }

    pub fn val_var(&self, var: &str) -> u32 {
        let mut min_d = u32::MAX;
        for m in self.terms.keys() {
            min_d = min_d.min(monomial_var_exp(m, var));
        }
        if min_d == u32::MAX {
            0
        } else {
            min_d
        }
    }

    pub fn div_by_var_pow(&self, var: &str, k: u32) -> Self {
        if k == 0 {
            return self.clone();
        }
        let mut terms = BTreeMap::new();
        for (m, c) in &self.terms {
            terms.insert(monomial_div_var_pow(m, var, k), c.clone());
        }
        Self { terms }
    }

    pub fn eval_single_var_zero(&self, var: &str) -> Self {
        let mut terms = BTreeMap::new();
        for (m, c) in &self.terms {
            if monomial_var_exp(m, var) == 0 {
                terms.insert(m.clone(), c.clone());
            }
        }
        Self { terms }
    }

    /// Leading term for RatFunc normalization: minimum monomial under `(-total_degree, lex_monomial)`.
    pub fn leading_term_for_norm(&self) -> Option<(&Monomial, &BigRat)> {
        self.terms
            .iter()
            .min_by(|(m1, _), (m2, _)| {
                let d1 = -(monomial_degree(m1) as i64);
                let d2 = -(monomial_degree(m2) as i64);
                d1.cmp(&d2).then_with(|| m1.cmp(m2))
            })
    }

    pub fn is_single_monomial_in(&self, allowed_vars: &BTreeSet<String>) -> bool {
        if self.terms.len() != 1 {
            return false;
        }
        let (m, _) = self.terms.iter().next().unwrap();
        m.iter().all(|(v, _)| allowed_vars.contains(v))
    }

    pub fn neg(&self) -> Self {
        let mut terms = BTreeMap::new();
        for (m, c) in &self.terms {
            terms.insert(m.clone(), c.neg());
        }
        Self { terms }
    }

    pub fn scale(&self, factor: &BigRat) -> Result<Self, String> {
        if factor.is_zero() || self.is_zero() {
            return Ok(Self::zero());
        }
        let mut terms = BTreeMap::new();
        for (m, c) in &self.terms {
            terms.insert(m.clone(), c.mul(factor)?);
        }
        Ok(Self { terms })
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, String> {
        let mut acc = self.terms.clone();
        for (m, c) in &rhs.terms {
            if let Some(existing) = acc.get_mut(m) {
                let sum = existing.add(c)?;
                if sum.is_zero() {
                    acc.remove(m);
                } else {
                    *existing = sum;
                }
            } else {
                acc.insert(m.clone(), c.clone());
            }
        }
        Self::from_terms(acc)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self, String> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        let mut combined_vars = self.vars();
        combined_vars.extend(rhs.vars());
        if combined_vars.len() > MAX_POLY_VARS {
            return Err(format!("polynomial distinct variables exceed MAX_POLY_VARS ({})", MAX_POLY_VARS));
        }

        let mut acc: BTreeMap<Monomial, BigRat> = BTreeMap::new();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &rhs.terms {
                let m = monomial_mul(m1, m2)?;
                let prod = c1.mul(c2)?;
                if let Some(existing) = acc.get_mut(&m) {
                    let sum = existing.add(&prod)?;
                    if sum.is_zero() {
                        acc.remove(&m);
                    } else {
                        *existing = sum;
                    }
                } else {
                    acc.insert(m, prod);
                    if acc.len() > MAX_POLY_TERMS {
                        return Err(format!("polynomial terms exceed MAX_POLY_TERMS ({})", MAX_POLY_TERMS));
                    }
                }
            }
        }
        Self::from_terms(acc)
    }

    pub fn pow_u32(&self, mut exp: u32) -> Result<Self, String> {
        if exp > MAX_POLY_DEGREE {
            return Err(format!("polynomial exponent exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
        }
        let mut acc = Self::one();
        let mut base = self.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(acc)
    }

    pub fn eval_point(&self, vals: &BTreeMap<String, BigRat>) -> Result<BigRat, String> {
        let mut acc = BigRat::zero();
        for (m, c) in &self.terms {
            let mut term_val = c.clone();
            for (v, e) in m {
                let xv = vals
                    .get(v)
                    .ok_or_else(|| format!("unbound variable '{}' during evaluation", v))?;
                let p = xv.pow_i32(*e as i32)?;
                term_val = term_val.mul(&p)?;
            }
            acc = acc.add(&term_val)?;
        }
        Ok(acc)
    }

    /// Substitutes `var := repl_num / repl_den`, returning homogenized numerator `P_hom`
    /// such that `P(repl_num / repl_den) = P_hom / repl_den^{deg_var(P)}`.
    pub fn subst_single_var_hom(
        &self,
        var: &str,
        repl_num: &Poly,
        repl_den: &Poly,
    ) -> Result<(Poly, u32), String> {
        let deg = self.degree_in(var);
        if deg == 0 {
            return Ok((self.clone(), 0));
        }
        let mut num_pows = Vec::with_capacity(deg as usize + 1);
        num_pows.push(Poly::one());
        for _ in 0..deg {
            let next = num_pows.last().unwrap().mul(repl_num)?;
            num_pows.push(next);
        }
        let mut den_pows = Vec::with_capacity(deg as usize + 1);
        den_pows.push(Poly::one());
        if !repl_den.is_one() {
            for _ in 0..deg {
                let next = den_pows.last().unwrap().mul(repl_den)?;
                den_pows.push(next);
            }
        }
        let mut acc = Poly::zero();
        for (m, c) in &self.terms {
            let (rest, e) = monomial_without_var(m, var);
            let mut rest_poly = Poly::zero();
            rest_poly.terms.insert(rest, c.clone());
            let mut term = rest_poly.mul(&num_pows[e as usize])?;
            if !repl_den.is_one() && e < deg {
                term = term.mul(&den_pows[(deg - e) as usize])?;
            }
            acc = acc.add(&term)?;
        }
        Ok((acc, deg))
    }

    /// Simultaneous substitution of variables mapped in `subs` into `self`.
    pub fn subst_multi(&self, subs: &BTreeMap<String, RatFunc>) -> Result<RatFunc, String> {
        if self.is_zero() {
            return Ok(RatFunc::zero());
        }
        let mut max_deg: BTreeMap<String, u32> = BTreeMap::new();
        for m in self.terms.keys() {
            for (v, e) in m {
                if subs.contains_key(v) {
                    let entry = max_deg.entry(v.clone()).or_insert(0);
                    if *e > *entry {
                        *entry = *e;
                    }
                }
            }
        }
        if max_deg.is_empty() {
            return Ok(RatFunc::from_poly(self.clone()));
        }

        let mut num_pows: BTreeMap<String, Vec<Poly>> = BTreeMap::new();
        let mut den_pows: BTreeMap<String, Vec<Poly>> = BTreeMap::new();
        let mut common_den = Poly::one();

        for (v, &d) in &max_deg {
            let rf = &subs[v];
            let mut np = Vec::with_capacity(d as usize + 1);
            np.push(Poly::one());
            for _ in 0..d {
                let next = np.last().unwrap().mul(&rf.num)?;
                np.push(next);
            }
            num_pows.insert(v.clone(), np);

            let mut dp = Vec::with_capacity(d as usize + 1);
            dp.push(Poly::one());
            if !rf.den.is_one() {
                for _ in 0..d {
                    let next = dp.last().unwrap().mul(&rf.den)?;
                    dp.push(next);
                }
                common_den = common_den.mul(dp.last().unwrap())?;
            }
            den_pows.insert(v.clone(), dp);
        }

        let mut acc = Poly::zero();
        for (m, c) in &self.terms {
            let mut rest_mon = Vec::new();
            let mut var_exps: BTreeMap<&str, u32> = BTreeMap::new();
            for (v, e) in m {
                if max_deg.contains_key(v) {
                    var_exps.insert(v.as_str(), *e);
                } else {
                    rest_mon.push((v.clone(), *e));
                }
            }
            let mut term = Poly::zero();
            term.terms.insert(rest_mon, c.clone());
            for (v, &d) in &max_deg {
                let e = *var_exps.get(v.as_str()).unwrap_or(&0);
                if e > 0 {
                    term = term.mul(&num_pows[v][e as usize])?;
                }
                let rf = &subs[v];
                if !rf.den.is_one() && e < d {
                    term = term.mul(&den_pows[v][(d - e) as usize])?;
                }
            }
            acc = acc.add(&term)?;
        }

        RatFunc::new(acc, common_den)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RatFunc {
    pub num: Poly,
    pub den: Poly,
}

impl RatFunc {
    pub fn zero() -> Self {
        Self {
            num: Poly::zero(),
            den: Poly::one(),
        }
    }

    pub fn one() -> Self {
        Self {
            num: Poly::one(),
            den: Poly::one(),
        }
    }

    pub fn from_rat(c: BigRat) -> Self {
        Self {
            num: Poly::from_rat(c),
            den: Poly::one(),
        }
    }

    pub fn from_poly(p: Poly) -> Self {
        Self {
            num: p,
            den: Poly::one(),
        }
    }

    pub fn var(name: &str) -> Self {
        Self {
            num: Poly::var(name),
            den: Poly::one(),
        }
    }

    pub fn new(num: Poly, den: Poly) -> Result<Self, String> {
        if den.is_zero() {
            return Err("division by zero in RatFunc".to_string());
        }
        if num.is_zero() {
            return Ok(Self::zero());
        }
        let (_, lc) = den
            .leading_term_for_norm()
            .ok_or_else(|| "empty denominator".to_string())?;
        if lc.is_one() {
            Ok(Self { num, den })
        } else {
            let inv = BigRat::one().div(lc)?;
            Ok(Self {
                num: num.scale(&inv)?,
                den: den.scale(&inv)?,
            })
        }
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn vars(&self) -> BTreeSet<String> {
        let mut v = self.num.vars();
        v.extend(self.den.vars());
        v
    }

    pub fn eq_exact(&self, rhs: &Self) -> Result<bool, String> {
        if self.den == rhs.den {
            return Ok(self.num == rhs.num);
        }
        let lhs_cross = self.num.mul(&rhs.den)?;
        let rhs_cross = rhs.num.mul(&self.den)?;
        Ok(lhs_cross == rhs_cross)
    }

    pub fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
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
            return Self::new(self.num.add(&rhs.num)?, self.den.clone());
        }
        let n1 = self.num.mul(&rhs.den)?;
        let n2 = rhs.num.mul(&self.den)?;
        let d = self.den.mul(&rhs.den)?;
        Self::new(n1.add(&n2)?, d)
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self, String> {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self, String> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        Self::new(self.num.mul(&rhs.num)?, self.den.mul(&rhs.den)?)
    }

    pub fn div(&self, rhs: &Self) -> Result<Self, String> {
        if rhs.is_zero() {
            return Err("division by zero in RatFunc".to_string());
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        Self::new(self.num.mul(&rhs.den)?, self.den.mul(&rhs.num)?)
    }

    pub fn pow_i32(&self, exp: i32) -> Result<Self, String> {
        if exp.unsigned_abs() > MAX_POLY_DEGREE {
            return Err(format!("RatFunc exponent exceeds MAX_POLY_DEGREE ({})", MAX_POLY_DEGREE));
        }
        if exp == 0 {
            return Ok(Self::one());
        }
        if exp > 0 {
            let e = exp as u32;
            Self::new(self.num.pow_u32(e)?, self.den.pow_u32(e)?)
        } else {
            if self.is_zero() {
                return Err("zero raised to negative power".to_string());
            }
            let e = exp.unsigned_abs();
            Self::new(self.den.pow_u32(e)?, self.num.pow_u32(e)?)
        }
    }

    pub fn subst_var(&self, var: &str, target: &RatFunc) -> Result<Self, String> {
        let (mut n_hom, d1) = self.num.subst_single_var_hom(var, &target.num, &target.den)?;
        let (mut d_hom, d2) = self.den.subst_single_var_hom(var, &target.num, &target.den)?;
        if !target.den.is_one() {
            if d1 > d2 {
                d_hom = d_hom.mul(&target.den.pow_u32(d1 - d2)?)?;
            } else if d2 > d1 {
                n_hom = n_hom.mul(&target.den.pow_u32(d2 - d1)?)?;
            }
        }
        Self::new(n_hom, d_hom)
    }

    pub fn subst_multi(&self, subs: &BTreeMap<String, RatFunc>) -> Result<Self, String> {
        let n_rf = self.num.subst_multi(subs)?;
        let d_rf = self.den.subst_multi(subs)?;
        n_rf.div(&d_rf)
    }

    pub fn eval_point(&self, vals: &BTreeMap<String, BigRat>) -> Result<BigRat, String> {
        let dn = self.den.eval_point(vals)?;
        if dn.is_zero() {
            return Err("rational function denominator vanishes at evaluation point".to_string());
        }
        let nm = self.num.eval_point(vals)?;
        nm.div(&dn)
    }

    /// Returns `Some(c)` if `self` is identically equal to constant rational `c` (`num == c * den`).
    pub fn as_constant(&self) -> Result<Option<BigRat>, String> {
        if self.num.is_zero() {
            return Ok(Some(BigRat::zero()));
        }
        let (m_d, c_d) = match self.den.leading_term_for_norm() {
            Some(pair) => pair,
            None => return Err("zero denominator".to_string()),
        };
        let c_n = match self.num.terms.get(m_d) {
            Some(c) => c,
            None => return Ok(None),
        };
        let ratio = c_n.div(c_d)?;
        let scaled = self.den.scale(&ratio)?;
        if scaled == self.num {
            Ok(Some(ratio))
        } else {
            Ok(None)
        }
    }

    /// Exact shifted-valuation limit `lim_{var -> target} self`.
    pub fn eval_limit(&self, var: &str, target: &RatFunc) -> Result<Self, String> {
        if target.vars().contains(var) {
            return Err(format!("limit target depends on bound variable '{}'", var));
        }
        let mut used = self.vars();
        used.extend(target.vars());
        used.insert(var.to_string());
        let mut u = "__lim_u".to_string();
        let mut idx = 1usize;
        while used.contains(&u) {
            u = format!("__lim_u{}", idx);
            idx += 1;
        }

        let shift_target = target.add(&RatFunc::var(&u))?;
        let shifted = self.subst_var(var, &shift_target)?;
        if shifted.num.is_zero() {
            return Ok(Self::zero());
        }
        let a = shifted.num.val_var(&u);
        let b = shifted.den.val_var(&u);
        if a < b {
            return Err("limit diverges (pole)".to_string());
        }
        if a > b {
            return Ok(Self::zero());
        }
        let num0 = shifted.num.div_by_var_pow(&u, a).eval_single_var_zero(&u);
        let den0 = shifted.den.div_by_var_pow(&u, b).eval_single_var_zero(&u);
        if den0.is_zero() {
            return Err("limit denominator vanishes after cancellation".to_string());
        }
        Self::new(num0, den0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_difference_quotient_cubic() {
        // lim_{h->0} ((x + h)^3 - x^3) / h == 3 x^2
        let x = RatFunc::var("x");
        let h = RatFunc::var("h");
        let xh3 = x.add(&h).unwrap().pow_i32(3).unwrap();
        let x3 = x.pow_i32(3).unwrap();
        let dq = xh3.sub(&x3).unwrap().div(&h).unwrap();
        let lim = dq.eval_limit("h", &RatFunc::zero()).unwrap();
        let expected = RatFunc::from_rat(BigRat::from_i64(3))
            .mul(&x.pow_i32(2).unwrap())
            .unwrap();
        assert!(lim.eq_exact(&expected).unwrap());
    }

    #[test]
    fn limit_pole_fails() {
        let h = RatFunc::var("h");
        let inv = RatFunc::one().div(&h).unwrap();
        assert!(inv.eval_limit("h", &RatFunc::zero()).is_err());
    }

    #[test]
    fn poly_caps_enforced() {
        // MAX_POLY_DEGREE = 32
        let x = Poly::var("x");
        assert!(x.pow_u32(32).is_ok());
        assert!(x.pow_u32(33).is_err());

        // MAX_POLY_VARS = 16
        let mut p = Poly::zero();
        for i in 0..16 {
            p = p.add(&Poly::var(&format!("v{}", i))).unwrap();
        }
        assert!(p.add(&Poly::var("v16")).is_err());
    }
}
