"""큰 문구 변경의 검출 손실을 피하기 위한 최소 수정·응답 표현 비교다."""
from evaluation.pathonly_candidates import BASE,LABELS,NEAR,OLD

def candidates():
    near=BASE.replace(OLD,NEAR)
    variants=[
        ('baseline',BASE,LABELS),
        ('open_word',BASE.replace('clear','open'),{'open':'clear','blocked':'blocked_suspected'}),
        ('yes_no',BASE.replace('Return ONLY clear or blocked.','Is the visible onward passage blocked? Return ONLY no or yes.').replace('clear:','no:').replace('blocked:','yes:').replace('for clear.','for no.'),{'no':'clear','yes':'blocked_suspected'}),
        ('free_word',BASE.replace('clear','free'),{'free':'clear','blocked':'blocked_suspected'}),
        ('turn_min',BASE.replace('ahead or beside objects.','ahead, sideways, or around a visible corner beside objects.'),LABELS),
        ('far_min',BASE.replace('A distant vehicle alone','A distant vehicle, rack or wall alone'),LABELS),
        ('cross_min',BASE.replace('Inspect the visible floor connection.','Inspect the visible floor connection, including a cross-aisle running left to right.'),LABELS),
        ('near_block_rule',near.replace('An isolated patch of empty foreground is insufficient for clear.',
            'Choose blocked if the foreground passage ends at nearby cargo, a rack, a closed door or a wall, even if some empty floor remains before it.'),LABELS),
        ('boundary_min',BASE.replace('People or equipment beside an open passage do not block it.',
            'People, equipment, racks or walls beside an open passage do not block it.'),LABELS),
        ('sequence_min',BASE.replace('Return ONLY clear or blocked.','Follow the visible aisle from the foreground before judging objects in the background. Return ONLY clear or blocked.'),LABELS),
    ]
    return variants
