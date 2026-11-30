import Lean

namespace Derivability

open Lean

-- Eligibility is fixed for a comparison. A projection cannot gain credit by
-- dropping an obligation or replacing its reference value.
def weight : Bool → Nat
  | true => 1
  | false => 0

def score (passes : α → Bool) : List α → Nat
  | [] => 0
  | item :: rest => weight (passes item) + score passes rest

theorem weight_mono (before after : Bool) (kept : before = true → after = true) :
    weight before ≤ weight after := by
  cases before with
  | false => exact Nat.zero_le _
  | true =>
    have matched := kept rfl
    cases matched
    exact Nat.le_refl 1

theorem score_mono (required : List α) (before after : α → Bool)
    (kept : ∀ item, before item = true → after item = true) :
    score before required ≤ score after required := by
  induction required with
  | nil => exact Nat.le_refl 0
  | cons item rest ih =>
    exact Nat.add_le_add (weight_mono (before item) (after item) (kept item)) ih

/-- info: 'Derivability.score_mono' does not depend on any axioms -/
#guard_msgs in
#print axioms score_mono

structure Obligation where
  target : String
  field : String
  expected : Json
  actual : Json

def Obligation.key (item : Obligation) : String × String :=
  (item.target, item.field)

def Obligation.passed (item : Obligation) : Bool :=
  item.expected.compress == item.actual.compress

def readObligation (row : Json) : Except String Obligation := do
  let target ← (← row.getObjVal? "target").getStr?
  let field ← (← row.getObjVal? "field").getStr?
  let expected ← row.getObjVal? "expected"
  let actual ← row.getObjVal? "actual"
  if target.isEmpty || field.isEmpty || expected.compress == "null" then
    throw "obligations require a target, a field, and a reference value"
  return {target, field, expected, actual}

def readSet (raw : String) : Except String (List Obligation) := do
  let rows ← (← Json.parse raw).getArr?
  let evidence ← rows.toList.mapM readObligation
  let keys := evidence.map Obligation.key
  if keys.isEmpty || keys.eraseDups.length != keys.length then
    throw "obligations must be nonempty and unique"
  return evidence

def compare (before after : List Obligation) : Except String (Nat × Nat) := do
  if before.length != after.length then
    throw "the obligation count changed"
  for old in before do
    let some new := after.find? (fun item => item.key == old.key) |
      throw s!"missing obligation {old.target}/{old.field}"
    if old.expected.compress != new.expected.compress then
      throw s!"reference changed for {old.target}/{old.field}"
    if old.passed && !new.passed then
      throw s!"derivability lost for {old.target}/{old.field}"
  return (score Obligation.passed before, score Obligation.passed after)

#guard (compare [⟨"generator", "field", .str "value", .null⟩]
  [⟨"generator", "field", .str "value", .str "value"⟩]).isOk

#guard !(compare [⟨"generator", "field", .str "value", .str "value"⟩]
  [⟨"generator", "field", .str "different", .str "different"⟩]).isOk

#guard !(compare [⟨"first", "field", .str "value", .str "value"⟩,
                  ⟨"second", "field", .str "value", .null⟩]
  [⟨"first", "field", .str "value", .null⟩,
   ⟨"second", "field", .str "value", .str "value"⟩]).isOk

end Derivability

def main (args : List String) : IO UInt32 := do
  let [baseline, candidate] := args |
    IO.eprintln "Usage: lean --run Derivability.lean BASELINE.json CANDIDATE.json" *> pure 2
  let before ← IO.FS.readFile baseline
  let after ← IO.FS.readFile candidate
  let result := do
    let old ← Derivability.readSet before
    let new ← Derivability.readSet after
    let (beforeScore, afterScore) ← Derivability.compare old new
    pure (beforeScore, afterScore, old.length)
  match result with
  | .ok (old, new, total) =>
    IO.println s!"Derivability: {old}/{total} → {new}/{total}"
    return 0
  | .error reason =>
    IO.eprintln reason
    return 1
