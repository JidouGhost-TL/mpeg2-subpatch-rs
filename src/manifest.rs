use serde::{Deserialize, Serialize};

pub const SLICE_SELECTION_SCHEMA: &str = "mpeg2-subpatch-slice-selection-v1";
pub const GOP_BUDGET_SCHEMA: &str = "mpeg2-subpatch-gop-budget-v1";
pub const MAX_SLICE_VERTICAL_POSITION: u8 = 0xaf;

/// Coded-picture slice ranges emitted for downstream container patchers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceSelectionManifest {
    pub schema: String,
    pub pictures: Vec<SlicePictureSelection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlicePictureSelection {
    pub picture_index: usize,
    pub first_slice: u8,
    pub last_slice: u8,
}

/// System-layer bytes which a container can donate to an MPEG-2 GOP without
/// changing that container's fixed sector footprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GopBudgetManifest {
    pub schema: String,
    pub gops: Vec<crate::GopBudget>,
}

impl GopBudgetManifest {
    pub fn new(gops: Vec<crate::GopBudget>) -> Self {
        Self {
            schema: GOP_BUDGET_SCHEMA.to_owned(),
            gops,
        }
    }

    pub fn validate(&self) -> Result<(), SliceSelectionError> {
        if self.schema != GOP_BUDGET_SCHEMA {
            return Err(SliceSelectionError::Schema(self.schema.clone()));
        }
        let mut seen = std::collections::BTreeSet::new();
        for budget in &self.gops {
            if budget.extra_bytes == 0 || !seen.insert(budget.gop_index) {
                return Err(SliceSelectionError::GopBudget {
                    gop_index: budget.gop_index,
                    extra_bytes: budget.extra_bytes,
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SliceSelectionError {
    #[error("unsupported MPEG-2 slice manifest schema {0:?}")]
    Schema(String),
    #[error("MPEG-2 slice manifest selects no pictures")]
    Empty,
    #[error("invalid MPEG-2 slice range {first_slice}..={last_slice} for picture {picture_index}")]
    Range {
        picture_index: usize,
        first_slice: u8,
        last_slice: u8,
    },
    #[error("invalid or duplicate MPEG-2 GOP budget {extra_bytes} for GOP {gop_index}")]
    GopBudget {
        gop_index: usize,
        extra_bytes: usize,
    },
}

impl SliceSelectionManifest {
    pub fn new(pictures: Vec<SlicePictureSelection>) -> Result<Self, SliceSelectionError> {
        let manifest = Self {
            schema: SLICE_SELECTION_SCHEMA.to_owned(),
            pictures,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), SliceSelectionError> {
        if self.schema != SLICE_SELECTION_SCHEMA {
            return Err(SliceSelectionError::Schema(self.schema.clone()));
        }
        if self.pictures.is_empty() {
            return Err(SliceSelectionError::Empty);
        }
        for picture in &self.pictures {
            if picture.first_slice == 0
                || picture.first_slice > picture.last_slice
                || picture.last_slice > MAX_SLICE_VERTICAL_POSITION
            {
                return Err(SliceSelectionError::Range {
                    picture_index: picture.picture_index,
                    first_slice: picture.first_slice,
                    last_slice: picture.last_slice,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_json_round_trip_uses_the_shared_contract() {
        let manifest = SliceSelectionManifest::new(vec![SlicePictureSelection {
            picture_index: 17,
            first_slice: 33,
            last_slice: 45,
        }])
        .unwrap();
        let json = serde_json::to_vec(&manifest).unwrap();
        assert_eq!(
            serde_json::from_slice::<SliceSelectionManifest>(&json).unwrap(),
            manifest
        );
        assert!(serde_json::from_slice::<SliceSelectionManifest>(
            br#"{"schema":"mpeg2-subpatch-slice-selection-v1","pictures":[],"extra":true}"#
        )
        .is_err());
    }

    #[test]
    fn consumer_range_limit_is_enforced_at_construction() {
        let error = SliceSelectionManifest::new(vec![SlicePictureSelection {
            picture_index: 17,
            first_slice: 1,
            last_slice: 0xb0,
        }])
        .unwrap_err();
        assert!(matches!(error, SliceSelectionError::Range { .. }));
    }

    #[test]
    fn gop_budget_manifest_rejects_zero_and_duplicate_budgets() {
        let valid = GopBudgetManifest::new(vec![crate::GopBudget {
            gop_index: 17,
            extra_bytes: 1_900,
        }]);
        valid.validate().unwrap();
        assert_eq!(
            serde_json::from_slice::<GopBudgetManifest>(&serde_json::to_vec(&valid).unwrap())
                .unwrap(),
            valid
        );

        for gops in [
            vec![crate::GopBudget {
                gop_index: 17,
                extra_bytes: 0,
            }],
            vec![
                crate::GopBudget {
                    gop_index: 17,
                    extra_bytes: 1,
                },
                crate::GopBudget {
                    gop_index: 17,
                    extra_bytes: 2,
                },
            ],
        ] {
            assert!(matches!(
                GopBudgetManifest::new(gops).validate(),
                Err(SliceSelectionError::GopBudget { .. })
            ));
        }
    }
}
