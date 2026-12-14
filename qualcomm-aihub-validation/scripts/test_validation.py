"""Offline behavioral tests for AI Hub validation helpers."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto

from validate_aihub import compare, local_prepare, file_hash, validate_state_map, validate_device_outputs
from types import SimpleNamespace


class ValidationTests(unittest.TestCase):
    def test_state_feedback_validation(self):
        x=SimpleNamespace(name='cache',shape=[1,2],type='tensor(float)')
        y=SimpleNamespace(name='next',shape=[1,2],type='tensor(float)')
        session=SimpleNamespace(get_inputs=lambda:[x],get_outputs=lambda:[y])
        validate_state_map(session,{'cache':[]},{'cache':'next'},3)
        with self.assertRaises(ValueError):validate_state_map(session,{'cache':[]},{},3)
        with self.assertRaises(ValueError):validate_state_map(session,{'cache':[]},{'cache':'missing'},3)
        y.shape=[1,3]
        with self.assertRaises(ValueError):validate_state_map(session,{'cache':[]},{'cache':'next'},3)

    def test_device_sample_count(self):
        validate_device_outputs({'y':[np.zeros(2)]},['y'],1)
        with self.assertRaises(ValueError):validate_device_outputs({'y':[]},['y'],1)
        with self.assertRaises(ValueError):validate_device_outputs({'x':[]},['y'],1)
        with self.assertRaises(ValueError):validate_device_outputs(None,['y'],1)

    def test_identical(self):
        x=np.arange(8,dtype=np.float32)
        self.assertTrue(compare(x,x,0,0,0)['passed'])

    def test_nonfinite_rejected(self):
        self.assertFalse(compare(np.ones(2),np.array([1,np.nan]),1,1,1)['passed'])

    def test_shape_rejected(self):
        self.assertFalse(compare(np.zeros(2),np.zeros((1,2)),1,1,1)['passed'])

    def test_both_criteria_required(self):
        x=np.ones(4)
        self.assertFalse(compare(x,x+0.1,1,1,0.01)['passed'])
        self.assertFalse(compare(x,x+0.001,0,0,1)['passed'])

    def test_zero_reference(self):
        self.assertTrue(compare(np.zeros(2),np.zeros(2),0,0,0)['passed'])
        self.assertFalse(compare(np.zeros(2),np.ones(2)*1e-5,0.01,0.01,0.02)['passed'])

    def test_local_preparation_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            g=helper.make_graph([helper.make_node('Identity',['x'],['y'])], 'identity',
                [helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,2])],
                [helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,2])])
            m=helper.make_model(g,opset_imports=[helper.make_opsetid('',17)])
            m.ir_version=9
            model=root/'model.onnx'
            onnx.save(m,model)
            inputs=root/'inputs.npz'
            np.savez(inputs,x=np.array([[[1,2]],[[3,4]]],np.float32))
            _,rows,refs,names=local_prepare(model,inputs,root)
            self.assertEqual(names,['y'])
            np.testing.assert_array_equal(refs['y'][1],rows['x'][1])
            np.savez(inputs,x=np.ones((2,1,2),np.float64))
            with self.assertRaises(ValueError):local_prepare(model,inputs,root)
            np.savez(inputs,wrong=np.ones((2,1,2),np.float32))
            with self.assertRaises(ValueError):local_prepare(model,inputs,root)
            np.savez(inputs,x=np.ones((2,2),np.float32))
            with self.assertRaises(ValueError):local_prepare(model,inputs,root)
            np.savez(inputs,x=np.full((2,1,2),np.nan,np.float32))
            with self.assertRaises(ValueError):local_prepare(model,inputs,root)
            self.assertEqual(len(file_hash(model)),64)


if __name__=='__main__':
    unittest.main()
