"""사람 판정 보존, 보정의 적용 범위와 두 경로 상태를 검증한다."""
import json
from pathlib import Path
import tempfile,unittest
from types import SimpleNamespace
from unittest.mock import Mock
from src.fast_queries import QUERIES,infer_queries,prepare_queries,query_settings,query_policy,states_from_calls


class StateRefinementTest(unittest.TestCase):
    def test_detail_mode_routes_only_equipment_to_larger_full_image(self):
        import hashlib
        from unittest.mock import patch
        from src.fast_state import encode_query_frames
        from src.fast_queries import query_image_edges
        self.assertEqual(query_settings('state_detail_v1'),query_settings('path_binary_v1'))
        self.assertEqual(query_image_edges('state_detail_v1',512),dict(people=512,equipment=640,path=512))
        def encoded(frame,edge,method):
            return f'image-{edge}',dict(sent_size=[edge,edge//2],sent_sha256=str(edge))
        with patch('src.fast_state.encode_frame',side_effect=encoded) as encode:
            uris,meta=encode_query_frames(object(),512,'opencv_area','state_detail_v1')
            self.assertEqual(encode.call_count,2)
            self.assertEqual(uris,dict(people='image-512',equipment='image-640',path='image-512'))
            self.assertEqual(meta['unique_encoded_images'],2)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'tokenizer.json').write_text(json.dumps({'model':{'vocab':{'no':52,'clear':53}}}))
            model=Mock(bundle_dir=directory)
            model.chat.side_effect=[SimpleNamespace(text=w,finish_reason='stop',token_ids=[1,2],prompt_tokens=100) for w in ('no','yes','clear')]
            states,calls=infer_queries(model,lambda **kwargs:kwargs,uris,'state_detail_v1')
            self.assertEqual(states,dict(people='not_observed',equipment='present',path='clear'))
            for field,record,call in zip(('people','equipment','path'),calls,model.chat.call_args_list):
                self.assertEqual(call.args[0][0]['content'][0]['image_url']['url'],uris[field])
                self.assertEqual(record['image_uri_sha256'],hashlib.sha256(uris[field].encode()).hexdigest())

    def test_person_and_runtime_biases_are_preserved(self):
        mode='state_refined_v1'
        self.assertEqual(query_settings(mode)[0],QUERIES[0])
        self.assertEqual(query_settings(mode),query_settings('path_binary_v1'))
        self.assertEqual(query_policy(mode)['word_biases'],{'equipment':{'no':.25},'path':{'clear':.3}})
        self.assertEqual(len(query_settings(mode)),3)
        self.assertEqual(set(query_settings(mode)[2][2].values()),{'clear','blocked_suspected'})
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'tokenizer.json').write_text(json.dumps({'model':{'vocab':{'yes':51,'no':52,'clear':53,'blocked':54}}}))
            words=[next(iter(labels)) for _,_,labels in query_settings(mode)]
            model=Mock(bundle_dir=directory)
            model.chat.side_effect=[SimpleNamespace(text=w,finish_reason='stop',token_ids=[1,2],prompt_tokens=100) for w in words]
            prepare_queries(model,mode)
            states,calls=infer_queries(model,lambda **kwargs:kwargs,'same-frame',mode)
            self.assertEqual(states,states_from_calls(calls,mode));self.assertEqual(model.chat.call_count,3)
            self.assertNotIn('logit_bias',model.chat.call_args_list[0].args[1])
            for (field,_,_),call,record in zip(query_settings(mode),model.chat.call_args_list,calls):
                bias=query_policy(mode)['word_biases'].get(field,{})
                self.assertEqual(record['word_bias'],bias)
                self.assertEqual(bool(call.args[1].get('logit_bias')),bool(bias))
                self.assertFalse(call.args[1]['reuse_context'])
                self.assertEqual(call.args[0][0]['content'][0]['image_url']['url'],'same-frame')

    def test_invalid_path_answer_is_rejected(self):
        calls=[dict(field=f,response=next(iter(labels)),finish_reason='stop') for f,_,labels in query_settings('state_refined_v1')]
        calls[-1]['response']='unknown'
        with self.assertRaises(ValueError):states_from_calls(calls,'state_refined_v1')


if __name__=='__main__':unittest.main()
