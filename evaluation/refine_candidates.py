"""장면 번호·정답을 넣지 않은 장비·경로 표현 후보를 보존한다."""

EQUIPMENT={
    'handling':("""Is identifiable industrial material-handling equipment visible in this image?
Count forklifts, pallet jacks, hand trucks, AMRs and purpose-built load-carrying transport carts. Recognizable partial equipment counts.
Do not count fixed machines, storage racks, worktables, jigs, fixtures, work platforms, stairs, pallets or cargo. Casters on a workstation or storage frame alone do not make it transport equipment. Ordinary road cars and dump trucks are outside this industrial-equipment category.
Answer ONLY yes, no, or unknown. Use yes only with identifiable handling equipment, no if none is identifiable in visible regions, unknown if an apparent handling vehicle cannot be identified. No explanation.""",{'yes':'present','no':'not_observed','unknown':'unknown'}),
    'vehicle':("""Do you see an actual forklift, pallet jack, hand truck, AMR or goods-transport trolley in this warehouse image?
Look for a recognizable vehicle body, forks, pallet-jack arms or the load bed and running gear of a transport trolley. A recognizable partial vehicle counts.
Racks, metal parts, pallets, assembly fixtures, wheeled workstands and work platforms are not these transport vehicles. Neither ordinary road traffic nor a vehicle pictured on a poster counts.
Return only yes, no or unknown. Use visible evidence only; do not guess hidden vehicles.""",{'yes':'present','no':'not_observed','unknown':'unknown'}),
    'category':("""Identify industrial transport equipment visible in this warehouse image.
Return ONLY forklift, jack, cart, or none.
forklift: identifiable forklift or industrial lift truck, including a recognizable partial one.
jack: a pallet jack or hand pallet truck.
cart: a recognizable hand truck, load-carrying trolley or mobile robot used for transporting goods.
none: none of these is identifiable. Storage frames, worktables, wheeled workstands, stairs, fixed machines, pallets and ordinary road trucks are not transport equipment for this task.
Use visible evidence only. Do not mistake the presence of casters or metal cargo alone for a transport vehicle.""",{'forklift':'present','jack':'present','cart':'present','none':'not_observed'}),
}
PATH={
    'side_passage':("""Can you see a connected open floor passage continuing ahead OR turning left or right in this warehouse image?
Answer ONLY yes or no.
yes: the foreground floor connects to an open passage or cross-aisle, including beside people or equipment. A wall, closed door or storage face beyond that open floor does not by itself close the visible side passage.
no: a nearby person, vehicle, cargo, rack or wall ends the passage and no connected side passage is visible. A close rack or closed door filling the view without a visible floor continuation is no.
Inspect floor continuity rather than just the object at the center. Do not infer hidden routes, motion or physical clearance.""",{'yes':'clear','no':'blocked_suspected'}),
    'floor_space':("""Classify the visible floor passage. Return ONLY clear or blocked.
clear: continuous open floor space extends ahead or to a side from the foreground. Include visible turns and cross-aisles. Objects bordering that floor, a distant wall and people beside it are not blockage.
blocked: a close identifiable obstacle interrupts the passage and there is no visible connected open floor beside it; or the camera faces a rack, wall or closed door with no visible continuation.
Inspect the whole lower part of the image, including both sides. Green floor can be part of the open passage; do not require the route to follow a painted center line. Do not assume a route through stored goods. Judge visible floor connection only, not safety or physical clearance.""",{'clear':'clear','blocked':'blocked_suspected'}),
    'compact_open':("""Look at the floor and space ahead. Is an open passage visible from here, including a turn or a passage beside objects?
Answer only yes or no.
Use yes when connected open floor is visible ahead or to either side. A person, vehicle or wall beside or beyond open floor does not by itself close the passage.
Use no when an identifiable nearby obstacle or a close rack, wall or closed door ends the passage and no connected open side passage is visible.
Do not infer hidden routes or judge physical clearance.""",{'yes':'clear','no':'blocked_suspected'}),
}

def candidates():
    return [('equipment',name,prompt,labels) for name,(prompt,labels) in EQUIPMENT.items()]+[
            ('path',name,prompt,labels) for name,(prompt,labels) in PATH.items()]
