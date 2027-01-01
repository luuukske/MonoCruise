# Changelog

All notable changes to MonoCruise are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Sections under each release (in order): `Security`, `Added`, `Changed`, `Fixed`, `Removed`, `Known`.

The `[Unreleased]` block accumulates changes between releases. `tools/release.py bump`
renames it to the released version and starts a fresh `[Unreleased]` above it.

## [Unreleased]

### Added
- **Coasting downhill**: cruise control now lets the truck roll a little over your set speed before it brakes gently, up to 5 km/h with the Efficiency acceleration style and 1 km/h with Normal. If you use the global limit or the road speed limit, it does not coast past those.
- **Traffic light countdown**: the cruise control panel can show the light ahead with the seconds until it changes. Turn it on under Show set speed on screen. It only shows when MonoCruise is sure which light is yours.
- **ACC stops for red lights**: with map data, ACC brakes gently for your own red light, eases off early when it is about to change, and waits at the line. Tap the gas or the set/+ button to go once it is green. It only acts on a light it is sure of, so keep watching the lights yourself.

### Changed
- **Calmer lane departure warning**: you can now touch the line next to an empty lane without a rumble, and changing lanes sets it off less often. Going over the line still warns, and nothing changes at the road edge or next to oncoming traffic.
- **Lighter on your CPU**: MonoCruise needs less of your processor and stutters less in busy traffic, mostly noticeable on older PCs. Features you switched off no longer use any of it in the background.

### Fixed

#### Automatic Emergency Braking (AEB)
- **Late or no braking when the vehicle ahead stops hard**: AEB assumed the vehicle ahead could not brake harder than a normal truck, so it could react late or not at all when a TruckersMP player stopped very hard. It now uses how hard they are really braking.
- **Late or no braking for a truck crawling across your lane**: in TruckersMP, AEB expected a slowly crossing or turning truck to clear your lane and could ignore it until just before the crash. It now brakes once the truck can no longer get out of your way.
- **Braking for vehicles driving next to you**: a small steering movement by someone in the next lane could set off AEB. It now ignores vehicles beside you while they can still steer clear, and brakes when you are catching up with one that is about to cut in on you.

## [1.2.0-preview.2] - 2026-12-19
**USE V1.2 EARLY PREVIEWS WITH CARE!**

### Added
- **ACC slows down for bends.** With map data, ACC spreads braking over the approach, holds a steady speed through the bend and speeds back up on the straights between bends, taking short bends at the speed you would drive them cutting the corner. A Corner speed style setting under ACC, separate from the acceleration style, sets how fast it takes them: Bus (for the Coaches DLC), Slow, Normal or Sport.
- **Better path prediction through lane changes, exits and roundabouts**: with map data, ACC and AEB now predict where you are driving from your steering, blinkers, the road ahead and nearby traffic instead of following the map lane alone, so ACC keeps to the right vehicle and AEB looks where you are actually going.

### Changed
- **Close-follow warning hard to notice**: the warning triangle alone was easy to miss, so the vehicle on the panel now turns orange with it.
- **Low braking intensity warning**: it popped up whenever the in-game slider sat under 100%. It now warns only below 85%.

### Fixed

#### Automatic Emergency Braking (AEB)
- **Clicks in the Volvo Trucks warning sound**: the extra brake sound could click when AEB started or stopped braking during a warning. It now fades in and out smoothly.
- **Brake assist too strong when you brake yourself**: braking lightly toward slowing traffic or into a roundabout could make AEB press the brake much harder than you did. It now only helps for a threat it is sure of, adds a little to a light press and builds up smoothly, and gives the full braking needed once you are braking firmly.
- **Short hard stabs of the brake for nothing**: a false trigger of a split second still braked hard for about a third of a second. Unless the threat is dead ahead in your lane, AEB now starts with a light brake for a tenth of a second before braking fully, and lets go as soon as the threat is gone.
- **Braking for vehicles a lane or more beside you**: AEB could brake for a vehicle driving in another lane, one ending its lane change in the next lane, an oncoming car passing in its own lane, or parked trucks in the lane you were leaving where your lane curved onto an exit. It now trusts their wobbly measured path for a shorter time, judges an oncoming car a lane over by where it is on the road and no longer reads your lane's own curve as you steering back, so a cut-in from further over is braked for a moment later.
- **No braking for a car braking ahead on a bend**: AEB could hold off for a car braking in your lane round a bend because its line of sight pointed off the road. With map data it now trusts the map that the car is in your lane.
- **Braking at junctions for traffic that clears or stays in its lane**: AEB could brake for a car or truck turning out of a side road into the oncoming lane, for one crossing in front of you that was going to clear, or for traffic on the road you were turning onto. It now expects a turn to tighten and end in its lane and, like a driver, waits a moment longer before braking for crossing traffic.

## [1.2.0-preview.1] - 2026-11-26
**HIGHLY EXPERIMENTAL**: expect hard braking from both ACC and AEB when not seeing any danger. **USE V1.2 EARLY PREVIEWS WITH CARE!**

### Added
- **Lane departure warning (beta)**: a new Lane departure option under Emergency Braking rumbles a force feedback wheel when you drift over a lane line, and MonoCruise installs its game plugin for it when you turn it on. With ACC on, the cruise control panel shows lane lines beside the distance lines (white when watching, dimmed while paused, red on the side it just acted on), and the live bottom bar turns that bottom corner of the screen red.
- **Map data for ACC, AEB and lane departure**: MonoCruise now reads the lane layout from the map files already in your ETS2, ATS or TruckersMP install. It reads the data as you drive, so the whole map never has to be loaded first and FPS is barely affected.
- **Close-follow warning on the cruise control panel**: with ACC on, the vehicle on the panel moves to the closest position and an orange warning triangle appears in front of it when you follow the vehicle ahead very closely for a few seconds, whether cruise control is engaged or not. It goes back to normal once you leave more room.

### Fixed

#### Pedals
- **Gas stuck and brake ignored during a PC stall**: if Windows or the disk stalled, MonoCruise could hold the gas, ignore your brake and, after repeated stalls, stop passing pedal input altogether. Driving no longer waits on the disk; if pedal output stalls, gas is released and your brake still gets through.

#### Adaptive Cruise Control (ACC)
- **Pulling away too hard in low gears**: ACC could overshoot with a gearbox with few gears or just after changing gearbox. It now uses your truck's gear ratios to estimate its pulling power from the start.
- **Jerky acceleration during gear changes**: ACC could ease off or kick back in when you or the vehicle ahead changed gear. Pulling away is smoother, while ACC still reacts immediately to braking ahead.
- **Braking too long after a quick brake tap in TruckersMP**: ACC could keep braking for about a second after the vehicle ahead released its brake. It now detects the end of the tap sooner.
- **Following too closely after a slowdown**: ACC could release its brake too early when a vehicle ahead briefly slowed down, then stay inside your chosen following distance. It now settles back at the set distance.
- **Braking for traffic further ahead**: ACC could brake for a slower vehicle in front of the truck you were following, even if that truck passed it. ACC now eases off the gas for traffic further ahead and brakes once it is really slowing.
- **Gas or brake pulsing while following**: ACC could repeatedly press and release the pedals during steady following or as the vehicle ahead eased onto or off its brake. A slightly harder slowdown could also get less braking than a softer one. Pedal input is now steadier, and braking builds and fades smoothly.

#### Automatic Emergency Braking (AEB)
- **Braking for vehicles merging or turning beside you**: traffic joining the next lane from a slip road or turning at a junction, including TruckersMP players, could appear to be entering your lane. With map data, AEB follows vehicles along their lanes and brakes when they leave them toward you.
- **Braking for cars turning out of a side road**: a car turning into the oncoming lane could appear to swing into yours as it straightened out. AEB now accounts for the turn finishing and stays quiet unless the predicted path reaches your lane.
- **Braking for traffic in another lane or on the shoulder**: vehicles in the next or oncoming lane, stopped queues on a bend, and vehicles parked beside the road could cause unnecessary warnings or braking. AEB uses map lanes, or the direction and formation of traffic on bends when map data is unavailable, to judge where they are. This also improves passing stopped traffic and taking sharp bends, while helping AEB brake sooner for a vehicle in your lane.
- **Braking while steering around vehicles at low speed**: in yards, junctions and tight turns, AEB could brake for parked vehicles you were driving around. It now better accounts for low-speed steering and vehicles you are moving away from.
- **Braking for a TruckersMP speed glitch**: a brief drop in another player's reported speed could look like an instant stop. AEB now limits its estimate to realistic braking.
- **Stopped or crashed TruckersMP trailers mistaken for moving traffic**: a trailer could pick up the speed of a passing truck, or fail to reflect a crash involving its own truck. Trailers are now matched to the truck pulling them, using TruckersMP's trailer link where available, and a crash on either part counts for the whole rig.
- **Missing vehicles crossing or moving into your path**: AEB could treat a TruckersMP car crossing or slowly turning across your path, an oncoming car drifting into your lane, or a vehicle beside you veering in as passing clear. It now checks how those vehicles are closing in and reacts when they approach you up close.
- **Braking late for a stopped vehicle around a bend**: AEB could miss a stopped or crashed vehicle in your lane until your truck entered the bend. With map data, it now looks further along your lane and brakes earlier.
- **Stopping too far behind a vehicle at low speed**: AEB used the same half-metre stopping gap for a slow approach as at motorway speed. It now stops closer at low speed while keeping the same gap at higher speeds.

#### Cruise control and vehicle geometry
- **Cruise control switched off after ACC or AEB braked**: releasing a firm automatic brake could be mistaken for you pressing the brake in game. Cruise control now disengages for your own braking rather than its own.
- **Volvo 9700 coach braked late or followed too closely**: MonoCruise placed the front of the coach over a metre behind its actual bumper. The corrected position improves AEB braking and ACC following distance.

#### Map and lane display
- **Lane lines shifted to the side where the centre gap changes**: the displayed lane could jump toward the middle or shoulder before lining up again. It now follows the lane through these changes, including where both road stretches continue.
- **Wrong or missing lane lines on ProMods and other map mods**: MonoCruise could show stock roads or miss roads added by a mod. It now follows the map packages loaded by the game. When reviewing a clip with the game closed, it uses those packages if the stock map does not fit the drive.
- **Cruise control panel and live bar stuttered in towns**: the displays could freeze for up to a second at busy junctions or when ACC acquired or switched the vehicle ahead. Lane processing through junctions now takes less work, keeping the displays smoother.

#### Keyboard bindings
- **Number row and numpad treated as the same keys**: assigning a number also triggered it from the other location. They are now separate, so numpad numbers need to be assigned again. Num Lock does not change which key is detected.

## [1.1.4-preview.1] - 2026-11-04
### Added
- **Gas and brake on one axis**: pedals that share one stick axis, resting in the middle with brake one way and gas the other, can be connected by tapping the brake and then the gas.

### Fixed
- **Pedals died on startup on some PCs**: MonoCruise could report a crash as soon as it opened and then stop reading the pedals until you restarted it. It now keeps reading them when the display driver will not start.
- **AEB could treat a stopped or crashing TruckersMP trailer as moving**: when another truck passed beside a stopped trailer, AEB could give the trailer that truck's speed, parked trailers could pick up a passing truck's speed too, and a crash seen on the truck was not applied to its trailer. Trailers are now matched to the truck actually pulling them, using TruckersMP's own trailer link where available, and a crash on either part counts for the whole rig.
- **AEB braked for cars turning out of a side road**: a car pulling out and turning into the oncoming lane looked like it would swing into your lane, so AEB could brake hard as it straightened out beside you. AEB now expects the turn to finish and stays quiet unless that path actually reaches your lane.
- **AEB braked when a TruckersMP player's speed glitched**: a brief dip in a player's reported speed could make AEB think they were stopping dead in front of you. It now assumes no harder braking than a vehicle can really do.
- **AEB braked for stopped traffic around a bend**: a queue standing on a bend ahead, including one waiting in the oncoming lane, could look like it was in your lane. AEB now reads the bend from the way the stopped vehicles face and from the line the queue forms.
- **AEB braked while you steered past something at walking pace**: in yards, junctions and tight turns AEB assumed the truck could barely steer at low speed, or that the turn would wrap on into parked vehicles beside it, so it braked for things you were clearly turning around. It now allows for the steering a slow truck really has and ignores vehicles you are pulling away from.
- **AEB missed some vehicles heading straight for you**: a TruckersMP car crossing your path, an oncoming car drifting into your lane, or a vehicle beside you veering in could be written off as passing clear. AEB now also checks the line each vehicle is really closing on and brakes when it is coming at you up close.
- **AEB was late for a stopped car round a bend**: AEB only saw a stopped or crashed vehicle in your lane once your truck had turned into the bend. With the map files it now looks ahead along your lane while you follow it and brakes earlier; everything else it brakes for is unchanged.
- **ACC accelerated in steps when pulling away**: at every gear change, the truck ahead's or your own, ACC eased off or kicked back in, so pulling away in a jam felt wobbly. ACC now rides through gear changes smoothly, and still reacts straight away when the truck ahead brakes.

## [1.1.3] - 2026-10-23
### Added
- **Hill assist can be turned off**: MonoCruise held the brake whenever you were stopped. A new hill assist switch, on by default, can turn that hold off so the truck rolls while you sit still; your own brake and emergency braking still work.

### Fixed
- **ACC braked for lagging TruckersMP players**: a lag spike looked like a truck stopping dead, and in jams ACC followed every small speed change of the player ahead. It now uses each player's real speed from TruckersMP's SDK, ignores short lag, and still brakes gradually for a truck that stays frozen.
- **AEB was late or blind to some TruckersMP trucks**: a truck ahead stopping hard took a moment to show, and below 50 km/h AEB could miss a truck backing across your lane or a car stopping in a jam. It now reacts as the truck brakes and watches players like AI traffic.
- **AEB braked for vehicles you were driving through**: ghosted players, including right after a teleport into a no-collision zone, or a vehicle sitting inside your truck could set AEB off, even at a standstill. They are now ignored until you are apart, and AEB lets go half a second after you stop.
- **Acceleration felt weak in town and the gas jumped in hard pulls**: Normal and Efficiency now pull properly up to town speeds and ease off toward the highway, Sport is full throttle with no cap, and ACC no longer holds them back on an empty road. The gas no longer jumps or sags at the end of a hard pull.
- **Cruise control, ACC and the speed limiter pumped the gas**: on a light truck, after a trailer change, or after driving on your own pedal, the gas could rock on and off about once a second. MonoCruise now learns your truck's pulling power steadily, and the limiter no longer jitters.
- **MonoCruise froze at times**: with "Help improve AEB and ACC" on, an AEB clip's screenshot could pause everything for a second or two, and a growing cruise control log could freeze the pedals when cruise first engaged. Both are fixed.

### Removed
- **Automatic horn**: the horn and airhorn switches are gone, as the horn did not come on reliably.

## [1.1.3-preview.3] - 2026-10-21
### Added
- **ACC follows the lanes through bends**: MonoCruise reads the lane layout from the map files already in your ETS2 or ATS install, and in TruckersMP the roads its launcher added, offline and read only, so ACC holds the right lead through bends and stops counting cars in the next lane. Without the map files it works as before.
- **Hill assist can be turned off**: MonoCruise held the brake whenever you were stopped. A new switch, on by default, turns that hold off so the truck can roll while you sit still. Your own brake still works, and so does emergency braking.

### Fixed
- **Gas pedal jumped while accelerating hard**: on a fast truck the gas stayed too high through a pull and then got chopped off. Below cruising speed it now eases off once the truck is clearly pulling harder than expected.
- **Acceleration styles felt weak in town and faded too early**: Normal and Efficiency now pull properly up to town speeds and ease off smoothly toward the highway, and Sport is full throttle with no cap. ACC no longer holds them back on an empty road or behind a car far ahead, and the gas no longer sags at the end of a full-throttle pull or climb.
- **Cruise control, ACC and the speed limiter pumped the gas**: on a light truck, after hooking or unhooking a trailer, or after a stretch of driving on your own pedal, the gas could rock on and off about once a second at a steady speed. MonoCruise now learns your truck's pulling power steadily across loads, so a few odd seconds can no longer throw it off, and the limiter no longer jitters the gas.
- **AEB braked for TruckersMP trucks overlapping yours**: after a teleport into a no-collision zone AEB didn't know it was in one, braked for the trucks sitting inside yours and held the brake at a standstill. Zones are now recognised after a teleport, a vehicle sitting inside your truck is always ignored, and AEB lets go half a second after you stop.

### Removed
- **Automatic horn**: the horn and airhorn switches are gone. The horn did not come on reliably.

## [1.1.3-preview.2] - 2026-10-18
### Fixed
- **AEB was slow to see a TruckersMP truck stop suddenly**: AEB smoothed the speed TruckersMP reports for each player, so a truck ahead crashing or stopping hard took a moment to show. AEB now switches to that speed as reported the moment a truck ahead brakes hard.
- **ACC overreacted behind TruckersMP players in slow traffic**: in jams ACC answered every small speed change of a player ahead, braking and accelerating with them. It now smooths those out, and still reacts sooner to real braking than before players' own speed was used.
- **AEB ignored slow TruckersMP traffic**: below 50 km/h AEB only reacted to other players closing much faster than you, so it could miss a truck backing across your lane or a car stopping in a jam. It now watches them like AI traffic.
- **AEB braked for vehicles you were driving through**: a TruckersMP player you were ghosting through, or an AI car appearing on top of your truck, could set AEB off, and once it was braking it kept going even inside a no-collision zone. AEB now lets go of players in a zone and ignores any vehicle that sits inside your truck until you are apart.

## [1.1.3-preview.1] - 2026-10-12
### Fixed
- **Braking for lagging TruckersMP players**: a player whose connection hiccupped looked like a truck stopping dead, so ACC could brake for nothing. MonoCruise now reads each player's real speed from TruckersMP's SDK, ignores short lag spikes, and still brakes gradually if a truck ahead stays frozen.
- **MonoCruise stalled for a moment when AEB stepped in**: with "Help improve AEB and ACC" on, the screenshot saved with each AEB clip paused all of MonoCruise, pedals included, for up to a second or two right as AEB warned or braked. The screenshot now runs alongside everything else without pausing it.
- **"Sending code has frozen" after turning on cruise control**: a cruise control log in the install folder kept growing and was read in full the first time cruise control engaged, which could freeze the pedals until MonoCruise restarted that part. The log is no longer written for drivers.

## [1.1.2] - 2026-10-11
### Added
- **Cruise control follows speed limit signs**: two new options. One changes your set speed at each new speed limit sign, the other caps your truck at the posted limit, or at your global limit if that is lower.
- **Retarder and engine brake turn cruise control off**: switching either on disengages cruise control, and a popup tells you when one of them keeps cruise from engaging.
- **Option to turn off the brake pedal deadzone**: cruise control can disengage the moment you touch the brake, or keep the deadzone so you can rest your foot on the pedal.
- **Choose the AEB warning sound and volume**: pick the original warning, a simple high beep, or a Volvo Cars, Volvo Trucks, Scania or Tesla-style warning, and set its volume. A test button plays a short sample so you can balance it against game audio; it does not brake.

### Changed
- **Fewer phantom jams in convoys**: ACC only watched the truck directly ahead of the lead, so one brake rolled back through a convoy into a standstill. It now looks three trucks ahead and lets go of the brake sooner after a hard stop, so convoys stop far less often and get back up to speed faster.
- **ACC follows bends better with your own truck's size**: ACC and AEB now read your truck's length, width and wheelbase from the game instead of assuming one size, so ACC's predicted path no longer drifts to the outside of bends.
- **Fewer shared AEB clips**: with "Help improve AEB and ACC" on, far fewer clips of everyday braking and of very fast or tight driving are sent, and the rest are capped per day. Clips where another driver cut in, crossed or reversed into your path are always sent.

### Fixed
- **AEB stepped in at the wrong moment**: it judged your truck's brakes from gentle braking and from every truck you had driven, and let go right after its first hard hit. It now learns your own truck's brakes, waits until a hard stop is needed, then brakes at about 85% of your truck's braking power right away and keeps braking.
- **AEB braked late in turns and for oncoming cars**: a stopped vehicle in your path while turning could be taken for one parked beside the road, and an oncoming car drifting over the centre line for one staying in its lane, until it was too late. AEB no longer waits past the last moment it can still stop for them.
- **AEB stopped far behind the vehicle ahead**: it placed your truck's front about 1.3 m further forward than it really is, so every AEB stop ended well short. It now stops about half a metre behind.
- **AEB braked for TruckersMP players in no-collision zones**: you drive through other players there, so AEB now ignores them inside a zone, and after it ends until you are clear of each other. This needs a small game plugin that MonoCruise installs by itself and TruckersMP lists as "MonoCruise".
- **AEB warned too late**: the warning often started only once AEB was already braking. For a vehicle ahead in your lane it now comes at least a second before AEB brakes, while crossing traffic stays quiet until AEB brakes because it so often turns away at the last moment.
- **AEB warning beeped without flashing**: when AEB braked while you were off the gas, the cruise panel and pedal bar stayed dark. Sound and flash now always go together, and both end once AEB has brought you to a stop.
- **Quick brake taps threw off brake learning**: a short stab on the brake could convince MonoCruise your truck brakes weaker than it does, so AEB stepped in earlier and cruise braked harder than needed. It now only learns from hard braking held for more than a second.
- **Pedals not found or mixed up**: pedal sets on their own USB cable, such as the MOZA CRP2, did not show up, a wheel or pedal set was lost after a firmware update, and on some sets a light tap was missed or brake and gas came out swapped. Pedals are now found and kept, and a light tap is enough to connect them.
- **Brake pedal revved the engine after launch**: on some pedal sets the first brake press after starting MonoCruise also gave half throttle. Each pedal now only moves with its own input.
- **Button assignment picked up pedals**: pressing a pedal while assigning a cruise button could bind it as that button. Only real buttons can be assigned now.
- **Hangs and repeating popups with button devices**: with a bound button device unplugged, while assigning buttons, or when connecting pedals on a rig with many devices, MonoCruise could hang briefly or repeat its "disconnected" popup every two seconds.
- **Game plugin and updates failed on a VPN or offline**: a shared VPN address quickly hits GitHub's download limit, so the game plugin did not install and the updater showed no connection. The updater now has a second way to find releases, and MonoCruise brings its own copy of the game plugin for when it cannot download the latest one.

### Known
- **Convoys can still jam**: at the closest gap setting, and in hard stops or stop-and-go traffic at the default setting, trucks at the back can still come to a stop.

## [1.1.2-preview.5] - 2026-10-10
### Changed
- **No-collision zone support has its own small game plugin**: MonoCruise no longer replaces the ETS2LA game plugin with a modified copy. It installs its own plugin next to it instead, which TruckersMP lists as "MonoCruise" and which keeps working across game updates.

### Fixed
- **AEB braked right after leaving a TruckersMP no-collision zone**: players you were still driving through when the zone ended stay ghosts until you separate, but AEB braked for them. It now ignores them until you are clear of each other.

## [1.1.2-preview.4] - 2026-10-10
(hopefully) the last preview build before v1.1.2. Any critical bugs can be reported and will be fixed before the stable v1.1.2 release.

### Changed
- **AEB warning sounds now repeat once more after the warning ends**: Simple, Volvo Trucks, Scania and Tesla styles play one extra full round after the warning clears, like the original. Volvo Trucks now sounds at least three rounds instead of four. This makes warning triggers more obvious and less confusing.

### Fixed
- **AEB braked late for oncoming cars drifting into your lane**: an oncoming car slowly crossing the centre line was treated as staying in its own lane until very late. AEB now brakes once its path clearly runs into your truck.

## [1.1.2-preview.3] - 2026-10-08
### Added
- **Option to turn off the deadzone for disengaging CC with the brake pedal**: Some people want it to disengage as soon as the pedal is touched, others want to be able to rest on the pedal

### Changed
- **Phantom jams in long convoys**: ACC only looked at the truck directly ahead of the lead, so one brake rolled back through the convoy into a standstill. It now looks three trucks ahead, so a steady or gently slowing convoy stops far less often.
- **Less hard braking in convoys**: trucks behind the lead braked hard less often and let go of the brake sooner after a hard stop, so fewer of them come to a standstill and speed comes back faster.

### Fixed
- **Game plugin and updates failed on a VPN or offline**: GitHub limits how often one internet address may ask for downloads and a VPN address is shared with many people, so the game plugin did not install and the updater showed no connection. The updater now has a second way to find releases, and MonoCruise brings its own copy of the game plugin for when it cannot download the latest one.
- **Pedals on their own USB cable were never found**: pedal sets that plug into the PC separately from the wheel, such as the MOZA CRP2, did not show up when connecting pedals. They are now detected.

### Known
- **Convoys can still jam**: at the closest gap setting, and in hard stops or stop-and-go traffic at the default setting, trucks at the back can still come to a stop.

## [1.1.2-preview.2] - 2026-10-07
### Added
- **Scania-style AEB warning**: a new warning sound that imitates modern Scania trucks, one repeating four-beep pattern for both the warning and the braking.
- **Engine brake turns cruise control off**: like the retarder, switching on the engine brake now disengages cruise control.

### Changed
- **Volvo Cars warning sounds more like the car**: it now ends with the soft repeat the real warning has.
- **No-collision zone plugin installs itself**: MonoCruise now puts the updated game plugin in place for ETS2 and ATS 1.61 by itself, so the TruckersMP no-collision zone fix no longer needs a manual download.

### Fixed
- **AEB braked too softly**: it stepped in early and then held only about half of what your truck can brake, which felt slow. It now waits until a hard stop is needed and brakes at about 85% of your truck's braking power right away, solo or with a trailer.
- **AEB warned too late**: the warning often started only once AEB was already braking. With a vehicle right ahead in your lane, stopped or driving your way, it now comes at least a second before AEB brakes, and for a parked one slightly off your path about half a second, while crossing traffic stays quiet until AEB brakes because it so often turns away at the last moment.
- **Brake learning thrown off by quick taps**: a short stab on the brake could convince MonoCruise your truck brakes weaker than it does, so AEB stepped in earlier and cruise braked harder than needed. It now only learns from hard braking held for more than a second.
- **AEB warning beeped without flashing**: when AEB braked while you were off the gas, the warning sounded but the cruise panel and pedal bar stayed dark, and after an AEB stop the beep kept going after the flash ended. Sound and flash now always go together, and both end once AEB has brought you to a stop.

## [1.1.2-preview.1] - 2026-10-06
### Added
- **Set speed adjusts to in-game speed limit**
- **CC disengages if retarder is active**
- **Choose the AEB warning sound and volume**: pick the original warning, a simple high beep, a Volvo Cars, Volvo Trucks or Tesla-style warning, and set its volume. All styles sound about as loud as the original and each behaves like the system it imitates: the Volvo Cars warning sounds once per emergency, and the Volvo Trucks warning adds a second sound on top while the truck brakes. A test button plays about a second of the warning so you can balance it against game audio (it does not brake).

### Changed
- **Fewer shared AEB clips**: with "Help improve AEB and ACC" on, far fewer clips of everyday braking and of very fast or tight driving are sent, and the rest are capped per day. Clips where another driver cut in, crossed or reversed into your path are always sent.
- **ACC and AEB size up your own truck**: they now read your truck's length, width and wheelbase from the game instead of assuming one size, so AEB stops a little closer behind the vehicle ahead and ACC's predicted path no longer drifts to the outside of bends.

### Fixed
- **AEB braked late for a stopped vehicle in a turn**: while turning, a stopped car or truck in your path could be taken for one parked beside the road or around the bend until it was too late to stop. AEB no longer waits past the last moment it can still stop for it.
- **AEB braked for TruckersMP players in no-collision zones**: you drive through other players there, so AEB now ignores them inside a zone (needs the updated game plugin).
- **AEB stepped in at the wrong moment**: it judged your truck's brakes from gentle braking and from every truck you had driven, assumed they take longer to bite than they do, ignored how hard your truck stops at full brake (much harder with the brake intensity slider turned up), and let go right after its first hard hit. It now judges your own truck's brakes, steps in early enough to stop in time, and keeps braking firmly after the first hit.
- **AEB stopped far behind the vehicle ahead**: it placed your truck's front about 1.3 m further forward than it really is, so every AEB stop ended well short, even from walking pace. It now stops about half a metre behind.
- **Brake pedal revved the engine after launch**: on some pedal sets the first brake press after starting MonoCruise also gave half throttle, until the gas pedal was touched once. Each pedal now only moves with its own input.
- **"Connect to pedals" missed or mixed up pedals**: on some pedal sets a tap was not detected, a light tap on a load-cell brake was too small to count, or brake and gas came out swapped or reversed. Taps are now measured from where each pedal actually rests, and a light tap is enough.
- **Pedals not found after a firmware update**: updating or renaming a wheel or pedal set made MonoCruise lose it, along with any buttons bound to it. It now finds the same device again.
- **Button assignment picked up pedals**: pressing a pedal while assigning a cruise button could bind the pedal as that button. Only real buttons can be assigned now, and a pedal that was already bound asks to be reassigned.
- **Hangs and repeating popups with button devices**: with a bound button device unplugged, while assigning buttons, or when connecting pedals on a rig with many devices, MonoCruise could hang briefly, and a device it could not read repeated its "disconnected" popup every two seconds.

## [1.1.1] - 2026-10-04
### Fixed
- **Hazards came on when you stomped the brake while stopped**: a hard press at a standstill switched the hazards on. They now only come on for a hard brake while driving.
- **AEB warning beeped too early**: approaching slower or stopped traffic, the warning sounded before you would normally start braking, and sometimes while you already were. It now waits until the stop is actually getting tight; when AEB brakes is unchanged.
- **AEB let go before the stop was done**: braking for stopped traffic in a bend, a car turning off, or a TruckersMP truck crossing, AEB could release halfway and brake again, or let go completely. It now keeps braking while the vehicle is still in your lane ahead.

## [1.1.1-preview.1] - 2026-10-03
### Fixed
- **Hazards came on when you stomped the brake while stopped**: a hard press at a standstill switched the hazards on. They now only come on for a hard brake while driving.
- **AEB warning beeped too early**: approaching slower or stopped traffic, the warning sounded before you would normally start braking, and sometimes while you already were. It now waits until the stop is actually getting tight; when AEB brakes is unchanged.
- **AEB let go before the stop was done**: braking for stopped traffic in a bend, a car turning off, or a TruckersMP truck crossing, AEB could release halfway and brake again, or let go completely. It now keeps braking while the vehicle is still in your lane ahead.

## [1.1.0] - 2026-10-02
[Watch the MonoCruise v1.1 trailer](https://ld-tech.org/media/monocruise-v1.1.webm)

MonoCruise rebuilt from the ground up. Coming from v1.0.x? Uninstall it first, then set up your pedals and buttons again. From here on MonoCruise updates itself.

### Added
- **Automatic Emergency Braking (AEB)**: watches the traffic along your path, warns you, and brakes for vehicles you would otherwise hit. Off by default; press the gas fully to override it.
- **Built-in updater**: MonoCruise tells you when an update is out and installs it for you. Your settings are kept.
- **ACC following distance**: four gap levels, set in the settings or changed while driving with an optional button.
- **Acceleration style**: pick how eagerly cruise control pulls away.
- **Global speed limit**: caps your truck at a set speed even with cruise off. A quick stab of the gas gets you past it.
- **Any button works**: cruise buttons can be wheel buttons, hat directions, keyboard keys or USB button devices like stalks.
- **Automatic game plugin install**: MonoCruise installs and updates the plugins it needs, also after a game update.
- **American Truck Simulator in mph**.
- **Help improve AEB and ACC**: opt-in sharing of short, anonymous recordings of AEB events. Off unless you tick it.

### Changed
- **ACC rebuilt**: finds the right vehicle in your lane through bends and lane changes, slows evenly for traffic and pulls away with it. It brake-checks far less than v1.0.
- **Cruise control learns your truck**: it learns how hard your truck accelerates and brakes with its current load, and compensates for hills.
- **New, more stable app**: a faster interface, and a part that crashes restarts on its own instead of taking MonoCruise down.
- **Autostart**: chosen in the installer and switched on or off in the settings. The old background checker that antivirus flagged is gone.

### Fixed
- **ACC unstable since ETS2 1.58**: it works properly on current game versions again.
- **ACC overreacting to TruckersMP lag spikes**.

### Known
- **ACC and AEB are still experimental**: ACC can brake harder than needed, and AEB can brake at junctions or for traffic changing lanes next to you.
- **Windows may warn when installing**: MonoCruise is not code-signed yet. Click "More info", then "Run anyway".

## [1.1.0-rc.26] - 2026-09-30
### Fixed
- **ACC lurched when pulling away behind slow traffic**: it waited too long when the truck ahead moved off gently or crept forward, then floored the gas and braked again, over and over. It now sees slow traffic moving sooner, pulls away and creeps along at its pace without stopping, and the gas no longer floors while the clutch is still engaging.
- **Hazards flashed while you were overriding cruise**: taking over with the gas still turned the hazards on whenever cruise wanted a hard brake. They now follow the brake that actually goes to the truck.
- **ACC braked harder than the truck ahead once you were already catching it**: in a line of traffic a modest slowdown could turn into a much harder brake, and the trucks behind copied it. The extra brake is now smaller while there is still room, and a close stop is unchanged.
- **ACC braked too hard for a stop, then rolled closer**: with Braking intensity raised in game, the learned brakes drifted far weaker than the truck really is, so cruise pressed much harder than it asked for and let off with gap left. The slider is now read correctly and the brakes relearn once after updating, and emergency braking no longer counts on extra brake from a raised slider.

### Removed
- **Status line at the bottom of the window**: the small terminal-style strip that echoed setup messages is gone, and the settings panel now uses the space. Pedal and button setup still show their progress on the buttons themselves.

## [1.1.0-rc.25] - 2026-09-28
### Fixed
- **Set speed and the pedal bar could vanish and stay gone**: after some alt-tab sequences they never came back until a restart or toggling an overlay. They now put themselves back on screen.
- **ACC braking for traffic was harsh and uneven**: it could brake late and hard, brake far harder than the stop needed and crawl the rest of the way, or jump to full brake for a hard stop or for traffic past that vehicle and then hang on. It now slows you evenly as soon as slower traffic is ahead, stays moderate beyond the vehicle directly ahead, lets go once that vehicle holds its speed, and only an imminent collision still gets full brake at once.
- **Emergency braking was slow to see a crash ahead in multiplayer**: a truck knocked backwards in a collision could still read as driving at full speed for a moment, and its stop was seen late. A vehicle that pitches, rolls or spins as it is pushed back is now treated as crashed straight away, and its stop is seen as it happens.
- **Emergency braking could react to a vehicle teleporting in multiplayer**: a parked vehicle that TMP moved to a new spot could read as driving fast and trigger a brake. A jump like that is no longer taken as speed.

## [1.1.0-rc.24] - 2026-09-24
### Added
- **You can get past a speed limit set too low**: holding the gas still holds you at the limit. A fast stab of the gas lets you past it. The limit comes back once you slow to less than 5 km/h over it.
- **A support prompt after 100 hours of driving**: a card asks for a share or a GitHub star, with links to the truck sim communities and Patreon. It never appears while MonoCruise sits minimised behind the game, and each dismissal pushes the next one much further out.
- **American Truck Simulator uses mph**: the cruise set speed, the speed of the vehicle ahead, the up and down steps, and the global speed limiter are in mph. Euro Truck Simulator 2 stays in km/h.

### Changed
- **Speed limiter brakes more gently**: a limit below the speed you are already doing eases the truck back, instead of braking hard.
- **Cruise is calmer in heavy traffic**: the quicker brake release from preview.23 made it jump back on the gas after every brake in stop-and-go. It now only helps you get going again from a crawl or a stop, and at road speed the brake eases off smoothly like before.

### Fixed
- **Emergency braking held on long after the danger had passed**: when a car cut in close ahead, AEB kept braking hard for seconds while it pulled away, until you floored the gas. It now lets go as soon as nothing is on a collision course.
- **"reset all settings" actually resets now**: the button reported success but changed nothing, so every setting stayed exactly as it was. Your driving hours and the support prompt schedule are deliberately kept, everything else goes back to default.
- **Clip screenshots on high-DPI displays captured only a corner of the game**: it now grabs the full game window, so on-screen text stays unreadable.
- **Emergency braking ignored the room you had to steer around something**: preview.23's new path prediction shrank the room AEB saw to swerve, so it braked where you could still have steered clear. It counts that room again.
- **Windows kept showing the version you first installed**: the installed apps list never followed in-place updates. MonoCruise now corrects it at startup and after every update.

## [1.1.0-preview.23] - 2026-09-21
### Added
- **ACC uses the same hazard lights as a hard brake**: hazards come on when ACC slams the brakes, and go off when it gets back on the gas.

### Changed
- **Cruise follows in-game Braking intensity**: cruise stays consistent when you move the slider. Emergency braking still uses the full brake.

### Fixed
- **Emergency braking misread where your vehicle was heading**: it assumed you always go where the wheel points, so a fast corner or a longer vehicle like a bus got a path tighter than the road. It follows what the vehicle is actually doing, not just the wheel.
- **Emergency braking stopped too close to crossing traffic**: a vehicle coming across was treated as only as large as its body, so a small change in speed or direction could still hit you. Crossing traffic gets extra room, including at a stop.
- **ACC kept braking after the car ahead stopped braking**: after a hard stop in front it let go so slowly you ended up far slower than traffic and had to press the gas yourself. It lets go once the car ahead stops slowing down.
- **ACC lost the car ahead on winding roads**: in bends it was slow to lock on, and one bad reading could throw the predicted road off so it saw nobody. It holds your lane through corners.
- **Reversing traffic on TruckersMP was barely tracked**: a truck backing up was mistaken for lag, so radar froze it and read about half its real speed. Short hiccups are still filtered out; a vehicle that keeps reversing is tracked as it moves.
- **Distance to the traffic ahead jittered**: your truck's position was a few frames out of step with the traffic around it, so the gap wobbled. Truck and traffic now come from the same moment in the game.

## [1.1.0-preview.22] - 2026-09-13
### Added
- **WebM clips in the updater**: release-note videos can be `.webm` as well as `.mp4`. a prep for v1.1 release trailer in the updater.

### Changed
- **Fewer clips sent when you help improve AEB/ACC**: clips where nothing ever came near you, and most of the ordinary "following a car at low speed" ones, are now kept on your machine instead of being sent. You will see the sent notification less often, and the clips that do go carry situations worth testing against. thanks again to everyone who has been testing and contributing with AEB/ACC clips!
- **Less AEB brake triggers at similar speeds**: added a required relative speed to ensure less close driving false positives.

### Fixed
- **ACC slow to pull away after a stop**: it waited until the vehicle ahead was already rolling at around 5 km/h before moving off. It now reacts to the gap opening instead of the other vehicle's speed, so it pulls away sooner, and closes up when traffic ahead inches forward.

- **A car coming into view read at half its real speed**: for the first third of a second after a vehicle entered radar range, its speed was measured over twice the time it had actually been tracked, so a car joining at 72 km/h showed as 36 and climbed back over the next few frames. ACC and emergency braking now get its real speed from the moment it appears.

- **Traffic braking hard could briefly read as speeding up**: on TruckersMP a vehicle slowing in front of you could suddenly show a jump in speed about a second later, well after the moment that caused it. Their speed is now read more accurately while they brake, so ACC and emergency braking respond to what they are actually doing.

- **Traffic hard braking the moment their position stuttered**: Their braking now carries through the lag freeze gap instead of pausing with it, so ACC and emergency braking keep reacting to a hard stop while it is happening.

- **AEB triggering while coupling a trailer**: AEB no longer reacts to a trailer sitting behind the cab while you are under 20 km/h, in reverse or forward. backing on to a fifth wheel and pulling out from under a dropped trailer both put the trailer inside the truck's path on purpose.

- **Emergency braking had hills backwards**: it treated every climb as if gravity were stealing brake force, so it grabbed early going uphill, and it gave you nothing at all going downhill, which is the one case where gravity really does eat into your braking. Downhill stopping distance is now accounted for properly and climbs no longer trigger early.

- **A crash or a steep drop could make AEB think the road was vertical**: if the truck ended up pitched right over, jackknifed or airborne, the hill correction ran on that attitude and could ask for full braking on its own. Anything steeper than a real road now counts as flat.

- **Emergency braking kept going after the car ahead had pulled away**: once it had braked for a car in front, it held the brake on until the gap grew to a full 1.5 seconds of following distance, measured as if the gap were standing still. At speed that meant it carried on slowing you for seconds after the other car had sped off. It now takes the opening gap into account, so it lets go once the space ahead is about to be clear, and still holds on when the car in front is close and only matching your speed.

- **Emergency braking reacting to traffic that was not slowing down**: shaky position data from other vehicles could briefly look like hard braking, so AEB could warn or brake behind traffic holding a steady speed. That false reading is gone.

## [1.1.0-preview.21] - 2026-09-05
this will be one of the last preview builds of v1.1.0 before the final v1.1 release. any critical bugs can be reported and will be fixed before the stable release. **thanks to everyone who has been testing and sending in AEB clips!**

### Changed
- **Emergency braking grabbed too early for traffic crossing ahead of you**: it used to work out how to come to a full stop at the point where your paths meet, even when the other vehicle would be long gone by the time you got there. It now works out how fast you can safely go through that point instead, and only brakes once passing behind them stops being possible.

### Fixed
- **CC panel flickered over the pedal bar**: when the cruise panel sat on the live pedal bar they kept swapping which was in front. The panel now stays put.
- **App froze when minimised without pedals**: minimising the window while pedals were missing could freeze and then crash MonoCruise. That should no longer happen.
- **ACC and AEB saw no traffic at all after a game update**: MonoCruise installed the game plugin built for one fixed game version, so on a newer game such as the 1.61 open beta it loaded but reported no vehicles at all, with nothing on screen to say so. It now installs the plugin for the game version you actually have, and warns you plainly when there is none for it yet instead of quietly installing the wrong one.

## [1.1.0-preview.20] - 2026-08-22
### Added
- **Pick how eagerly cruise control accelerates**: a new Acceleration style setting under Cruise Control offers Efficiency, Normal and Sport. Normal is the default. Efficiency eases off soon after pulling away and stays gentle; Sport uses way more engine power to pull away faster.

- **Set how far ACC follows**: there is now a following-distance setting under Adaptive Cruise Control with four steps, from closest to farthest. You can also bind buttons to change it while driving, under the cruise control buttons in the settings. Bind only one and it cycles through all four.

### Fixed
- **Throttle crept up after every gear change**: cruise control nudged the accelerator up a few percent for a few seconds after each shift, even though nothing about the road or your set speed had changed. It was misreading the brief pause in pulling power during a shift as the truck being weaker than it is, and had been quietly under-rating every truck because of it.

### Changed
- **Cruise control pulled away too slowly and pushed too hard at speed**: it used to aim for the same acceleration at 15 km/h as at 85 km/h. It now accelerates noticeably harder from low speed and eases off as you get faster, and it no longer asks for more than your truck and load can actually deliver.

- **ACC follows a little further back by default**: the starting following distance moved up one step.
- **ACC's following distance setting now sets how relaxed it drives**: a farther setting is calmer about the gap, a closer one stays eager and pulls up to the vehicle ahead sooner, and neither goes slack just because the vehicle ahead is a long way off. A vehicle pulling away from you barely counts any more, since the gap is opening on its own, unless you are already close behind it. The gap you settle at is unchanged on every setting.

### Fixed
- **AEB braked without making a sound**: when a vehicle cut in and then moved away again, AEB kept braking but the alert never played, so the first thing you noticed was the truck slowing on its own. The alert now sounds for as long as AEB is braking.
- **ACC braked too late and far too hard for stopped vehicles**: it would coast in with a light brake and then slam on hard at the last moment. It now starts slowing early and stops with roughly half the braking force, no jolt. In a test where the stopped vehicle only came into view at 110 m, ACC used to hit it.
- **Wheel and stalk buttons could not be assigned with the game closed**: clicking a cruise control button in the settings and pressing a button on your wheel, stalk or gamepad did nothing unless the game was running, while keyboard keys assigned fine. Assignment now works with the game closed, and buttons you already assigned show up as pressed there too.
- **AEB braking for traffic under a bridge**: MonoCruise used to see cars under bridges as on your road due to a straight-ahead check. It now follows the road's shape and checks each vehicle's tilt to tell if it's actually on your route. Cars under bridges within 30 m are now ignored.
- **ACC losing the vehicle ahead on hills at speed**: that same straight line went badly wrong over crests and dips, and the faster you went the further ahead your lead was, so it fell outside the slack and ACC let go of it. Above 85 km/h it was dropping 4 % of the traffic it should have been following, and over 11 % on steep grades. Both are now effectively zero.

## [1.1.0-preview.19] - 2026-08-13
### Changed
- **AEB intervention popup**: the intervention popup now a notice. a long time ask from a community member, i forgot about...

### Fixed
- **AEB beep cut off the moment the warning ended**: the alert stopped mid-chirp as soon as AEB let go, often while you were still braking or coasting. It now finishes the current beep and plays one more after the warning clears.

## [1.1.0-preview.18] - 2026-08-13
### Changed
- **AEB holds its braking force instead of easing off near the end**: the head start it reserves for the brakes to build up was being re-charged every moment, so as you slowed it quietly handed that distance back and the braking faded away while the warning was still going. It is now paid once, when AEB commits. Stops are shorter, and hold a steady force the whole way.


### Fixed
- **Cruise late on hills**: the pedals barely moved with the slope, so speed ran away downhill before cruise braked. Real grades now move them sooner.
- **AEB beeped with no warning on the cruise panel**: a warning that appeared and vanished in a moment could still play the full sound after the icon had already missed it. The beep now waits until the warning holds, and braking to dismiss it cuts the sound at once.
- **AEB still beeped during light cruise or one-pedal braking**: a small ACC or OPD brake did not count as braking, so the warning kept sounding while MonoCruise was already slowing you. Any of that brake now silences it. Hard automatic braking still warns you.
- **No screenshot on TruckersMP clips**: clips sent to help improve AEB/ACC from multiplayer had no picture of the road. They include one again.
- **AEB braking with trailers**: fixed early/late AEB triggers and slow stops after hooking up, plus trailer brake delay is now realistic for all rigs; braking adjusts instantly to your current setup.

## [1.1.0-preview.17] - 2026-08-11
### Changed
- **ego's collision box**: changed the collision box to be more accurate to the game (Volvo FH6 780 6x4).
- **AEB steps in slightly later on traffic in your own lane**: preview.12 made it engage earlier for vehicles squarely in front of you, which turned out to feel over-eager now that braking eases off properly. It waits as long as it does for everything else again, and brakes harder when it does commit.

### Fixed
- **ACC randomly losing tracking**: ACC was randomly losing tracking of the lead vehicle. this was caused by the new road prediction model, which was (still is really) not fully implemented. this has been fixed by adding a failsafe to the tracking system.
- **AEB grabbed the brakes early at low speed**: a timer forced it to engage whenever a collision was about a second and a half away, even when barely any braking was needed. At crawl speed that stopped you a metre or two short of the vehicle in front; it now waits until real braking is actually called for.
- **AEB braking was all-or-nothing**: every trigger went straight to the floor instead of braking as hard as the situation needed, so a 65 km/h stop finished around 5 m short of the vehicle ahead. It now works out what your rig can really do from its axles and weight, eases off as the gap closes, and still uses everything when a crash can't be avoided.
- **Weight was wrong after dropping a trailer**: with a job still assigned, MonoCruise kept counting cargo you were no longer pulling and read an empty cab as nearly four times its real weight. That threw off braking, throttle response and creep until you hooked up again.

## [1.1.0-preview.16] - 2026-08-10
### Fixed
- **MAJOR: preview.15 closed instantly on startup**: the build was missing one of its own files, so MonoCruise quit before the window ever appeared. It was broken for about an hour after release, and this build fixes it. If you are on preview.15, update.

## [1.1.0-preview.15] - 2026-08-10
### Added
- **Help improve AEB/ACC**: added a feature to send clips to help me improve the AEB/ACC system filtering system. this does not store any personal information or data, it is only used to help me improve MonoCruise's behavior. **Please turn this on so i can improve AEB/ACC!**

### Changed
- **Bold text whighter**: the bold text is now lighter to give a higher contrast withe the rest of the text.
- **General AEB filtering improvements**
### Fixed
- **Cruise control detected double presses**: a quick press could change the set speed twice, or switch cruise on and straight back off. One press is now one press.
- **Confirmation card layout**: the confirmation card now has a more consistent layout and is now alwayscentered.

## [1.1.0-preview.12] - 2026-08-07
### Added
- **Road prediction model**: ACC used to work out your lane from your own steering wheel, which only ever describes the road *behind* you. It now predicts the road ahead from the paths the traffic in front is actually driving, and knows how far out that prediction is still worth trusting (not used by AEB yet). Since this is what picks your lead, it settles a family of long-standing complaints:
  - **Parked and shoulder vehicles grabbed from far away**: one standing off to the side could become your lead from 60 m back.
  - **Lead dropped halfway through a curve**: the car ahead stopped counting well before it left your lane, so you accelerated into the bend and then braked late.
  - **Your lane placed to the outside of tight bends**: sharp corners read as gentler than they are, by over a metre at 60 m ahead. Motorway curves were never affected.
  - **Seconds of hesitation on winding roads**: the collision warning could speak up before ACC had accepted a car that was simply slower than you.
  - **Standing vehicles treated as the most certain target on the road**: they now have to earn it, and one you watched drive into place before it stopped still counts properly.
  - **The predicted lane jumped around in traffic and through corners**: both are damped now, without making it sluggish.
  - **The prediction faded in and out with traffic all around**: more traffic holding the same road now makes it steadier rather than shakier.
  - **Oncoming traffic was ignored entirely**: it now counts too, which is most of the difference on two-way roads.
  - **Slow to pick up a lead and slow to let one go**: roughly a fifth off both.
  - **The prediction gave up in tight, low-speed corners**: it cut off partway round junctions, roundabouts and hairpins, and tracking went with it. It now follows a corner the whole way round.
  - **Slow traffic read as standing still and took too long to pick up**: it kept too little of its own path to place in a lane. Slow vehicles directly ahead are now picked up in about a third of the time.
  - **Queued traffic did not help ACC recognise itself**: stopped vehicles lined up along the road now back each other up. One standing on its own is treated exactly as before, and a line that does not match the road you are on counts for nothing.

- **ACC intelligently handles lane changes**: ACC now looks at if you are passing, getting passed or just have a vehicle you don't want to follow next to you. This new system is also able to keep the vehicle you are trying to pass into account while doing the lane change.

### Fixed
- **ACC braked hardest for the targets it was least sure about**: full emergency braking could fire on a vehicle it had barely started tracking, usually something parked near the road. Maximum braking now needs the same confidence the rest of ACC uses, and close-range emergency braking is unchanged.
- **AEB braked late for traffic stopping ahead (TMP)**: a vehicle braking to a standstill in front of you could be mistaken for a stalled connection, so MonoCruise kept reading it as still moving for up to a second and a half and left the emergency brake far too late.
- **AEB warned after a crash with nothing in front of you**: being flipped, launched, or left sitting at a steep angle could set off the collision warning and add brake help on its own, with no vehicle anywhere near. A slope alone no longer counts as a hazard.
- **AEB braked for oncoming traffic on gentle bends**: on a long motorway curve a car coming the other way lined up with your bonnet from 40-90 m out and read as head-on, even though it passed cleanly. MonoCruise now checks whether the two of you are actually converging before braking, so traffic measured to pass clear is left alone. Genuine wrong-way drivers are unaffected.
- **AEB braked while turning at junctions and roundabouts**: holding a tight steering angle projected your path across the road you were turning onto, so traffic already on it looked like a collision from 30-60 m away. Far-off crossings found this way no longer trigger the brake; anything close still does.
- **AEB braked for vehicles driving alongside you at the same speed**: a neighbour in the next lane you were neither catching nor being passed by could set off a hard brake mid-turn. Braking cannot avoid a sideways contact, so it no longer tries, unless the other vehicle is measurably drifting into you.
- **AEB missed a vehicle pulling out in front of you and stopping**: something merging in from a side road at a shallow angle was treated as uncertain cross-traffic and had to prove itself for too long, so the brake came late or not at all. Traffic heading the same way as you is now recognised straight away.
- **AEB left it too late on stopped and slow traffic in your own lane**: it warned about the vehicle ahead but waited until the situation needed almost everything the brakes had before stepping in. For traffic squarely in your lane it now steps in earlier, while everything it is less sure about is unchanged.
- **AEB stayed quiet about oncoming traffic that was actually coming at you**: a vehicle far enough to the side on paper was written off as a safe pass even when its measured path was aimed straight at you. A measured head-on course is no longer waved through.

## [1.1.0-preview.11] - 2026-07-24
### Changed
- **Prevent duplicate popups**: duplicate popups are now prevented by checking the dedup_key of the popup message.

### Fixed
- **MAJOR: pedals dead after updating from 1.0**: after an update the game could load the old plugin beside the new one and swallow gas and brake entirely while the UI still looked fine. The leftover plugin is now disabled automatically at startup; restart the game once after the message appears.
- **AEB still beeped while you were braking**: the warning kept sounding for a moment after every alert, and light braking did not count as braking at all. A gentle dab on the pedal now silences it, and so does ACC slowing for the hazard. Hard automatic braking still warns you.
- **AEB brake help arrived too late when you braked gently**: the extra braking force AEB adds on top of yours only switched on once you were already braking hard enough not to need it. It now fades in smoothly from a light dab, so gentle braking into a hazard gets help instead of nothing.
- **Speed limiter fighting ACC at the limit**: with the global limit on, ACC holding right at the cap could get brake stabs from the limiter's overshoot protection over tiny speed drifts. Overshoot protection now stays out until you are properly over the limit, so ACC has room to work.

### Known
- **Brake capacity vs vehicle weight**: after a loaded job the learned max brake can stay low (about right for ~28 t cargo, far too low once empty), so AEB times stops as if the truck still brakes weakly. Ceiling policy was loosened so hard settled braking can raise it again; that is only a workaround. The mass-adjusted brake baseline underneath is still wrong and needs a real fix.

## [1.1.0-preview.10] - 2026-07-23
### Added
- **AEB intervention popup**: a warning popup now confirms when Automatic Emergency Braking holds long enough to count as a real intervention, not a flicker.

### Changed
- **internal docs reorganized into README.md and AGENTS.md files**: the internal docs were scattered across the codebase, making it difficult to find the information i needed. they have been organized into README.md and AGENTS.md files to make it easier to find the information i need.
- **Smarter speed-limiter braking on hills**: the limiter now brakes progressively harder the further you are over the limit, and eases off when the truck is already slowing on its own, so downhill and crest overshoots come back sooner without surprise brake piles. I would even say, it is better than most irl limiters. I outsmarted them.

### Fixed
- **Loaded truck slow to come back down to the set speed**: after a long climb the truck could sit above the set speed or the speed limit for tens of seconds with the throttle still feeding in. It now drops the throttle right away and brakes when it needs to.
- **False emergency stop with foot off the brake**: on Windows the pedal reader could mis-time a resting brake and slam full emergency stop. Timing and slam detection now ignore an untouched pedal.
- **AEB warning sound silent**: the warning beep failed to load its sound file; it plays again.

## [1.1.0-preview.9] - 2026-07-22
### Changed
- **ACC speed filtering smoothed out (TMP)**: ACC now reads its own filter chain instead of sharing one with AEB, so AEB's hard-brake responsiveness no longer leaks jitter into ACC's throttle/brake behavior. AEB's crash and lag detection are unaffected.

### Fixed
- **ACC disengages when accelerating**: auto-neutral now owns the gearbox when shifting to neutral. ACC now ignores neutral when auto-neutral owns the gearbox.
- **ACC hugs the leading vehicle on hard braking**: a side effect of the smoothing above, follow gap on a hard stop was tighter than intended. ACC now backs off sooner while staying just as smooth.
- **AEB braked late for crashed traffic (TMP)**: a vehicle crashing ahead could be mistaken for network lag, and network lag for a crash, delaying the emergency brake by up to a second. Crash and lag are now told apart reliably and a confirmed crash gets AEB's fastest response.

## [1.1.0-preview.8] - 2026-07-21
### Added
- **Autostart / auto-close**: starting with a game already running opens MonoCruise minimized and auto-quits it after the game closes; without a game everything behaves as before.
- **Game plugin auto-install**: a missing or outdated game plugin is now installed automatically at startup, with a reminder to restart the game.

### Fixed
- **AEB slow to recognize a stopped lead**: hard-braking traffic now switches to a responsive speed estimate, while steady driving keeps the existing smooth filtering.
- **AEB taps skewed learned brake strength**: short brake pulses taught from mid-transient readings, throwing off AEB timing. Learning now waits for braking to stabilize; hard AEB stops still teach it fast.
- **Hill starts blocked on steep grades**: a small rollback made the hill-hold keep braking against the gas. It now releases as soon as the truck stops rolling back.
- **Anti-creep too strong at launch**: weak engines couldn't overcome the creep-cancel brake; it now releases much earlier on the gas pedal.
- **Live pedal bar drops on pause**: pausing the game no longer makes the pedal bar look like cruise control disengaged.
- **AEB warn beeps while ACC brakes**: ACC follow-braking no longer triggers the AEB warning sound.
- **Updater install icon brightens with progress**: stage icons no longer fade in with install percent; progress stays on the connecting lines only.
- **Limiter brake lights fade**: Releasing brake with speed limiter active now keeps the smooth timeout fade, instead of instantly cutting lights if still on the gas.
- **Update popup delay fixed**: spacing now tracks when the popup is actually shown, not just when update checks occur.

### Known
- **ACC disengages at standstill**: when using auto-neutral, ACC disengages when starting again. this will be fixed in preview.9.

## [1.1.0-preview.7] - 2026-07-20
### Added
- **Auto-neutral at stops** (opt-in): shifts to neutral at low speed whenever the brake is on and the gas is off; off by default in settings.
- **Gear-engage creep cushion** (OPD or auto-neutral only): mapper creep cancel while D/R is closed; 100% on OPD brake, faded out with OPD gas so launch is smooth without killing reverse lights.
### Changed
- **AEB brakes at the last moment**: engagement threshold raised to 85% of usable capacity, standoff buffer reduced 1.6 m -> 0.2 m, and the speed-proportional response margin cut 0.45 s -> 0.10 s (physical actuator lag). AEB now waits for the last-point envelope instead of braking seconds early; the clip corpus keeps arbitrating WHICH targets are threats, not when to brake.
- **ACC follows AI vehicles at the true gap**: lead distance came from the same asymmetric bodies, so ACC held ~1.5-4 m more real gap than commanded behind AI traffic. Same gap setting now means the same physical gap.
- **Smoother low-speed braking**: creep compensation on the user brake path, proportional brake-hold release, and OPD pedal-cliff smoothing near standstill.
- **Speed limiter fixes**: stale-target re-clamp and no more surge when engaging at the cap.
### Fixed
- **USB button / stalk assignment**: HID capture no longer waits a half-second confirmation window that marked early presses as noise and made buttons look dead. Also fixed joystick-class devices pygame skips (e.g. MOZA Multi-function Stalk) so they are scanned via HID, opened by the correct interface path, and covered by declaring `hidapi` as a runtime dependency.
- **AEB braking for air behind AI traffic**: the collision model placed every AI vehicle's body asymmetrically around its position, extending it 1/3 of its length past the real rear bumper (~1.6 m on cars, ~4 m on trucks). AEB braked for that phantom, felt as a constant "invisible wall" behind SP traffic. Bodies are now symmetric, matching where vehicles actually are (validated against the AEB debug radar and live standoff measurements).
- **AEB brake pumping**: one approach could engage, release mid-stop while still closing, and re-engage up to 3 times. Braking itself pushed the internal "required decel" under the release threshold. An active event now holds until the threat actually resolves (target clears, pulls away, or you stop): one continuous brake per event.
- **Brake capacity estimate rotting**: the learned max-brake estimate drifted from ~9 down to ~4 m/s2 during normal driving (gentle presses extrapolate badly on the game's progressive brake curve), making AEB believe the truck brakes 3x worse than it does and fire at 2-3x the needed distance. Normal driving now only drifts the estimate slowly; AEB braking events (deep, honest presses) re-teach it fast.

## [1.1.0-preview.6] - 2026-07-16
### Changed
- **Release workflow**: creator of the version now correctly mentioned on the release instead of `github-actions[bot]` and added minor changes to release script. this is basically a test run.

## [1.1.0-preview.5] - 2026-07-16
### Added
- **Pedals lost banner**: banner now shows your pedals disconnected, just like v1.0.4.
- **Update available popup**: a popup to notify the user of an update. this can be turned off in the setting.
### Fixed
- **Connect pedals actually work**: wired up the connect button to be more reliable and actually work.
- **AEB/ACC speeds after pause**: vehicle speeds collapsed to ~0 on unpause (and similar hitches) because kinematics used wall-clock time across the gap; radar now integrates on the game's simulatedTime and holds filters while sim time is frozen.
- **AEB general improvements**: capsule bodies + ego-arc steering wiggle were beeping on adjacent-lane overtakes and passes; parallel-margin scaling, rear-overtaker filter suppress, and braking-worsens for cleared rear overtakers kill the class-A/B phantoms (clips f0b2ace6 etc.).
- **ACC oscilate at full throttle**: ACC would be switching between 95% throttle and 100% caused by the downshifting.
### Changed
- **ACC follow distance**: made the distance more realistic. the original values were placeholders.
- **AEB less sensitive**: changed back the AEB brake latch from 70% max brake to 80% max brake.
- **ACC smoother in SP**: SP now uses the same filtering from TMP as it showed so much success, i wanted to move the two systems together. only crash detection and lag detection stays for TMP only.
- **Less AEB shadow_near**: changed the shadow near to only clip about 6/h.
- **Limiters more responsive**: limiters react faster to speed changes and hold their speed more accuratly. 

## [1.1.0-preview.4] - 2026-07-11
### Fixed
- **AEB corner filtering**: filtering for AEB improved **MASIVELY** using clips gathered from AEB clipper (testers only), mostly focusing on corners, but general improvements can be seen.
- **AEB improved brake capacity**: improved the stability of the brake capacity estimation for correct AEB triggering. this prevents late reaction from the AEB system previously seen in one of the clips.
- **Highway slow queue FN**: fixed a (really really bad) bug in the AEB filtering causing slow moving traffic to be ignored when above certain high speed. also found thanks to the clipping.
- AEB clipping irregularities
- **OPD known issues**: reverted to legacy code. sending_thread caps opdgasval now, not just raw gas input. opd offset actually effects the gas output now. hard to get moving at slow speeds.

## [1.1.0-preview.3] - 2026-07-09
### Added

- **AEB clip capture** (debug mode only): when AEB triggers, MonoCruise saves a short replay clip plus a screenshot thumbnail to `%LocalAppData%/MonoCruise/`. Intended for testers to report false positives or missed detections. Send clips manually (no automatic upload). You'll get an on-screen notification when a clip is saved.

### Changed

- **Debug mode off by default**: developer tools (AEB radar view, clip capture) now require enabling debug in settings. Preview builds previously had this on.
- **Updater hands off after installing**: once an update completes, the updater shows the finished state for a moment, starts MonoCruise and closes itself.

### Fixed

- **AEB false triggers in corners**: cross-traffic that sweeps clear at intersections no longer fools the threat filter, and AEB won't engage when the target's movement already shows it will pass beside you. (thanks to eary AEB clips captured by me)
- **Updater self-updates now actually apply**: the updater's own new version used to be staged but never swapped in. A file the running updater keeps open blocks the swap, and the staged update was silently discarded afterwards. MonoCruise now applies the staged updater files once the updater has closed. This also removes the broken in-place swap that could leave an old updater unable to reach GitHub.

## [1.1.0-preview.2] - 2026-07-06

### Added

- **Updater closes MonoCruise for you**: clicking Update while MonoCruise is running now asks the app to shut down cleanly (settings saved, pedals released) instead of showing an error. If it will not close within 15 seconds, the old "Close MonoCruise before updating" message still appears.

### Changed

- **Failed updates show in red**: when an update fails, the stage it failed on (download/install) turns red in the updater's progress column.

### Fixed

- **Updater window icon**: the updater now shows the MonoCruise icon in its title bar and on the taskbar instead of the default icon.
- **AEB debug view no longer opens on every start**: the developer radar view now only appears in debug mode.

## [1.1.0-preview.1] - 2026-07-06

A ground-up rewrite focused on **stability** and **performance**, with a more reliable take on every existing feature: plus a built-in updater and on-screen notifications.

### Added

- **In-app updater**: installs new releases from GitHub without reinstalling; your config and logs are kept.
- **Stable / Preview update channels**: pick your channel in settings — Preview builds are released earlier and may contain bugs.
- **On-screen notifications**: always-on-top popups for updates, errors, and onboarding tips.
- **Lead-vehicle speed readout**: the lead truck's speed now shows on the CC panel above your set speed.
- **Multi-device button assignment**: cruise-control buttons can be assigned to any joystick button, hat direction, keyboard key, or USB button device (e.g. a button stalk) — click a configure button in settings and press the input. Assigned buttons light up while pressed, and an Unassign button clears a single binding.
- **ETS2 v1.60 support** (thanks to the automatic SDK fetcher).
- **Rewritten auto-start checker**: now simpler and antivirus-friendly — uses telemetry for game detection (no process or registry scanning), with installer-based startup opt-in and a plain-language log. Details in `checker/README.md`.
- **Global speed limiter**: a highly accurate global limiter so your truck never exceeds that set speed (useful for Trucky, for example).

### Changed

- **Keeps running when something breaks**: rewritten to one independent thread per subsystem, with a watchdog that detects a crashed or frozen part and restarts it automatically.
- **Faster, smoother UI**: switched from CustomTkinter to GPU-accelerated PySide6, lowering CPU usage and clearing a class of visual bugs.
- **More reliable ACC**: reworked lead-vehicle selection (arc-based in-lane scoring) sharply reduces the brake-checking the old ACC was prone to, and now accounts for road-trains (trailers-of-trailers).
- **Reworked AEB**: arc-trajectory geometry with staged braking (warning brake, then full brake) in place of the old straight-line check.
- **Self-tuning pedals**: gas/brake output now calibrates to your hardware over time (with per-gear learning), plus road-load/hill feedforward and a gearshift hold for smoother, more consistent control.
- **Automatic SDK installer**: automatically fetches the latest SDK for the latest ETS2/ATS version.
- **Thread-safe settings & logging**: settings save atomically with no global variables (faster and race-free), and errors can still surface via popup even after a worker thread crashes.
- **Much smaller downloads**: the installer and update packages no longer bundle unused Qt components (roughly 75% smaller).

### Fixed

- **Hazard flickering** during AEB braking.
- **CC vs. brake conflicts**: game braking now reliably disengages CC, and CC / limiter / user-pedal priority no longer fight each other.
- **CC panel on every display**: scale changes apply live (no restart), and the panel stays put on 4K and across mixed-DPI monitors.
- **Pedal bar misplacement** after waking from sleep.
- **One-Pedal braking** under speed-limiter mode.
- **Hazards** sometimes not switching off on acceleration.
- **Popup crash** on early `getattr()` calls.
- **Single-instance check**: MonoCruise now uses a named mutex instead of a process-name scan (which matched the app's own process in packaged builds); a second copy exits cleanly.
- **Release builds on PyInstaller 6**: the updater spec's script path stopped resolving under PyInstaller 6's spec-relative path rule.

**Known issues**

- ACC gap level can't be changed while actively following a lead vehicle: runtime adjustment is coming in a future update.
- AEB is experimental and can false-trigger in corners and during lane changes, so it is **disabled by default** — enable it in settings. **Use with care**.

