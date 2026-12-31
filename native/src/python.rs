use std::collections::BTreeMap;

use numpy::IntoPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

use crate::{
    beatmap::Beatmap,
    ruleset,
    settings::{Mods, Overrides, Settings},
};

#[pymodule]
mod parsecore_native {
    #[pymodule_export]
    use super::{PyBeatmap, PyDifficulty};
}

#[pyclass(name = "Difficulty", module = "parsecore_native", frozen, get_all)]
struct PyDifficulty {
    mods: u32,
    stars: f64,
    max_pp: f64,
    max_pp_classic: f64,
    max_combo: u32,
    skills: BTreeMap<&'static str, f64>,
}

#[pyclass(name = "Beatmap", module = "parsecore_native", frozen)]
struct PyBeatmap {
    map: Beatmap,
}

impl PyBeatmap {
    fn settings(&self, mods: u32, overrides: Overrides) -> PyResult<Settings> {
        let supported = Mods::new(mods)
            .ok_or_else(|| PyValueError::new_err(format!("unsupported mods: {mods}")))?;
        Ok(Settings::new(&self.map, supported, overrides))
    }
}

#[pymethods]
impl PyBeatmap {
    #[new]
    #[pyo3(signature = (data, max_objects=None))]
    fn new(py: Python, data: &[u8], max_objects: Option<usize>) -> Self {
        Self {
            map: py.detach(|| Beatmap::parse(data, max_objects)),
        }
    }

    #[getter]
    fn mode(&self) -> u8 {
        self.map.mode as u8
    }

    #[getter]
    fn object_count(&self) -> usize {
        self.map.objects.len()
    }

    #[getter]
    fn objects_pruned(&self) -> bool {
        self.map.objects_pruned
    }

    #[pyo3(signature = (mods, *, ar=None, cs=None, od=None))]
    fn difficulties(
        &self,
        py: Python,
        mods: Vec<u32>,
        ar: Option<f32>,
        cs: Option<f32>,
        od: Option<f32>,
    ) -> PyResult<Vec<PyDifficulty>> {
        let overrides = Overrides { ar, cs, od };
        let settings = mods
            .iter()
            .map(|&mods| self.settings(mods, overrides))
            .collect::<PyResult<Vec<_>>>()?;
        let evaluation = py
            .detach(|| ruleset::difficulties(&self.map, &settings))
            .map_err(PyValueError::new_err)?;
        Ok(mods
            .into_iter()
            .zip(evaluation.difficulties)
            .map(|(mods, difficulty)| PyDifficulty {
                mods,
                stars: difficulty.stars,
                max_pp: difficulty.max_pp,
                max_pp_classic: difficulty.max_pp_classic,
                max_combo: evaluation.max_combo,
                skills: difficulty.skills.into_iter().collect(),
            })
            .collect())
    }

    #[pyo3(signature = (mods=0, *, ar=None, cs=None, od=None))]
    fn factors<'py>(
        &self,
        py: Python<'py>,
        mods: u32,
        ar: Option<f32>,
        cs: Option<f32>,
        od: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let settings = self.settings(mods, Overrides { ar, cs, od })?;
        let factors = py
            .detach(|| ruleset::factors(&self.map, settings))
            .map_err(PyValueError::new_err)?;
        let named = PyDict::new(py);
        for (name, value) in factors {
            named.set_item(name, value)?;
        }
        Ok(named)
    }

    #[pyo3(signature = (mods=0, *, ar=None, cs=None, od=None))]
    fn strains<'py>(
        &self,
        py: Python<'py>,
        mods: u32,
        ar: Option<f32>,
        cs: Option<f32>,
        od: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let settings = self.settings(mods, Overrides { ar, cs, od })?;
        let strains = py
            .detach(|| ruleset::strains(&self.map, settings))
            .map_err(PyValueError::new_err)?;
        let named = PyDict::new(py);
        for (name, values) in strains {
            named.set_item(name, values.into_pyarray(py))?;
        }
        Ok(named)
    }
}
